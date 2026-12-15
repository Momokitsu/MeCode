"""在临时工作区验证文件保护、配置来源和会话边界。"""

import io
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from test_approval import FakeClient

from mecode.cli import app as main
from mecode.core.agent import stream_agent_turn
from mecode.core.conversation import AgentMode, ToolCall, ToolResult
from mecode.core.prompts import ModeState
from mecode.extensions.hooks import Hooks
from mecode.extensions.memory import Memory
from mecode.extensions.skills import discover
from mecode.models.adapters import AnthropicAdapter, OpenAIAdapter
from mecode.security import clean_env
from mecode.session.context import compact, estimate
from mecode.session.history import Session
from mecode.settings import Settings
from mecode.tools.changes import Changes
from mecode.tools.registry import ToolRegistry, execute_tool


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = base / "repo"
        (self.root / ".mecode").mkdir(parents=True)
        self.home = base / "data"
        self.home.mkdir()
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "MECODE_HOME": str(self.home),
                    "MECODE_MCP_DEMO": "0",
                    "DEEPSEEK_API_KEY": "fake-for-local-test",
                },
            )
        )
        self.cfg = Settings.read(self.root)
        self.session = Session(self.cfg)
        self.registry = ToolRegistry(self.root)
        self.registry.changes = Changes(self.root, self.session.folder)
        self.registry.bind_results(self.session.results)

    def invoke(self, name, args, approve=lambda *_: True):
        return execute_tool(name, args, registry=self.registry, request_approval=approve)

    def test_refused_budget_keeps_original_checkpoint(self):
        self.session.replace_history([{"role": "user", "content": "已保存"}])
        model = Mock()
        reserve = Mock(side_effect=ValueError("超出预算"))
        with (
            patch("mecode.core.agent.detect_environment"),
            patch("mecode.core.agent.render_environment_context", return_value="mock"),
            self.assertRaisesRegex(ValueError, "超出预算"),
        ):
            list(
                stream_agent_turn(
                    model,
                    self.session,
                    "未发出的请求",
                    tools=[],
                    session_context=(),
                    mode_state=ModeState(),
                    reserve_request=reserve,
                )
            )
        reserve.assert_called_once()
        model.stream_response.assert_not_called()
        restored = Session(self.cfg, self.session.sid)
        self.assertFalse(restored.interrupted)
        self.assertEqual(restored.user_prompts, ["已保存"])

    def test_failed_clear_preserves_saved_and_current_history(self):
        self.session.replace_history([{"role": "user", "content": "保留问题"}])
        with patch("mecode.session.history.save_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.session.replace_history([])
        self.assertEqual(self.session.user_prompts, ["保留问题"])
        self.assertEqual(Session(self.cfg, self.session.sid).user_prompts, ["保留问题"])

    def test_read_result_follows_current_session(self):
        self.cfg.result_chars = 512
        preview = self.session.results.limit(ToolResult("z" * 900))
        key = re.search("[0-9a-f]{32}", preview.content).group()
        self.assertIn("zzz", self.invoke("read_result", {"id": key}).content)
        self.registry.bind_results(Session(self.cfg).results)
        self.assertTrue(self.invoke("read_result", {"id": key}).is_error)
        self.registry.bind_results(self.session.results)
        self.assertIn("zzz", self.invoke("read_result", {"id": key}).content)

    def test_config_trust_and_data_boundaries(self):
        (self.home / "config.toml").write_text('model="a"\nbash_rules=[["allow","pwd"]]')
        project = self.root / ".mecode/config.toml"
        project.write_text('model="b"\nbash_rules=[["deny","pwd"]]')
        cfg = Settings.read(self.root, model="cli")
        self.assertEqual(cfg.model, "cli")
        self.assertEqual(len(cfg.rules), 2)
        for text in (
            'base_url="https://example.invalid"',
            'bash_rules=[["allow","pwd"]]',
            '[mcp.remote]\nbearer_env="DEEPSEEK_API_KEY"',
            "workers=100",
        ):
            project.write_text(text)
            with self.assertRaises(ValueError):
                Settings.read(self.root)
        self.assertNotIn("DEEPSEEK_API_KEY", clean_env())

    def test_session_cas_diff_and_undo(self):
        target = self.root / "space name.py"
        target.write_bytes(b"first\r\n")
        args = {"path": str(target)}
        self.assertIn("first", self.invoke("read_file", args).content)
        target.write_bytes(b"second")
        edit = {**args, "content": "third"}
        self.assertTrue(self.invoke("write_file", edit).is_error)
        self.registry.changes = Changes(self.root, self.session.folder)
        self.assertTrue(self.invoke("write_file", edit).is_error)
        self.invoke("read_file", args)

        def race(*_):
            target.write_bytes(b"user")
            return True

        self.assertTrue(self.invoke("write_file", edit, race).is_error)
        self.assertEqual(target.read_bytes(), b"user")
        self.invoke("read_file", args)
        result = self.invoke("write_file", edit)
        self.assertIn("+third", result.content)
        target.write_bytes(b"other")
        with self.assertRaises(ValueError):
            self.registry.changes.undo()
        self.assertEqual(target.read_bytes(), b"other")
        target.write_bytes(b"third")
        Changes(self.root, self.session.folder).undo()
        self.assertEqual(target.read_bytes(), b"user")

    def test_undo_new_file_identity_and_multiple_steps(self):
        path = self.root / "created.py"
        args = {"path": str(path)}
        for text in ("original", "next"):
            self.assertFalse(self.invoke("write_file", dict(args, content=text)).is_error)
        self.registry.changes.undo()
        self.assertEqual(path.read_text(), "original")
        self.registry.changes.undo()
        self.assertFalse(path.exists())
        self.assertFalse(self.invoke("write_file", dict(args, content="same")).is_error)
        path.rename(self.root / "moved")
        path.write_text("same")
        with self.assertRaises(ValueError):
            self.registry.changes.undo()
        self.assertTrue(path.is_file())

    def test_secret_exclusion_results_and_isolation(self):
        env = self.root / ".env.local"
        env.write_text("sensitive")
        self.assertTrue(self.invoke("read_file", {"path": str(env)}).is_error)
        self.assertNotIn("sensitive", self.invoke("grep", {"pattern": "sensitive"}).content)
        self.assertTrue(self.invoke("glob", {"path": str(self.home), "pattern": "*"}).is_error)
        self.cfg.result_chars = 512
        result = self.session.results.limit(ToolResult("fake-for-local-test" + "z" * 900))
        key = re.search("[0-9a-f]{32}", result.content).group()
        self.assertLessEqual(len(result.content), 512)
        self.assertNotIn("fake-for-local-test", self.session.results.expand(key))
        with self.assertRaises(FileNotFoundError):
            Session(self.cfg).results.expand(key)
        with self.assertRaises(ValueError):
            self.session.results.expand("../config")

    def test_protocol_checkpoints_compaction_and_usage(self):
        for protocol, adapter in [("openai", OpenAIAdapter), ("anthropic", AnthropicAdapter)]:
            cfg = replace(self.cfg, protocol=protocol)
            session = Session(cfg)
            calls = [ToolCall("glob", '{"pattern":"*.py"}', str(i)) for i in range(2)]
            with (
                patch("mecode.core.agent.detect_environment"),
                patch("mecode.core.agent.render_environment_context", return_value="mock"),
            ):
                for i in range(4):
                    events = list(
                        stream_agent_turn(
                            adapter(FakeClient(calls)),
                            session,
                            f"Q{i}",
                            tools=[],
                            session_context=(),
                            mode_state=ModeState(),
                            registry=self.registry,
                        )
                    )
                    self.assertEqual(events[-1].reason, "completed")
            session.save(pending=True)
            restored = Session(cfg, session.sid)
            self.assertTrue(restored.interrupted)
            self.assertEqual(restored.usage["prompt_tokens"], 80)
            self.assertEqual(restored._history, session._history)
            tail = compact(restored._history)
            self.assertTrue(tail[0]["content"].startswith("[历史摘要]"))
            self.assertEqual(tail[1:], restored._history[len(restored._history) // 2 :])
            if protocol == "anthropic":
                self.assertEqual(tail[2]["content"][0]["signature"], "mock")
                self.assertEqual([r["tool_use_id"] for r in tail[3]["content"]], ["0", "1"])
            else:
                self.assertEqual([r["tool_call_id"] for r in tail[3:5]], ["0", "1"])
            cfg.window = cfg.reserve + estimate(tail) + 10
            self.assertLess(len(restored.fit(restored._history, 0)), len(restored._history))
            with self.assertRaises(ValueError):
                restored.fit(restored._history, cfg.window)
            self.assertEqual(restored._history, session._history)
            other = Session(
                replace(cfg, protocol="anthropic" if protocol == "openai" else "openai"),
                session.sid,
            )
            self.assertNotEqual(other.sid, session.sid)
            self.assertEqual(len(other._history), 1)
            self.assertEqual(list(Session(replace(cfg, root=self.home)).listing()), [])

    def test_memory_skills_hooks(self):
        memory = Memory(self.cfg)
        memory.run("set project language Python", [])
        memory.run("extract user preference", ["use tests"])
        self.assertIn("Python", memory.context(self.root))
        other = Memory(replace(self.cfg, root=self.home))
        self.assertNotIn("Python", other.context(self.home))
        self.assertIn("use tests", other.context(self.home))
        with self.assertRaises(ValueError):
            memory.run("set user x fake-for-local-test", [])
        memory.run("delete project language", [])
        skill = self.root / ".mecode/skills/foo"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: review\ndescription: check\n---\nreview $ARGUMENTS"
        )
        (skill / "note.txt").write_text("attached")
        review = discover(self.cfg)["review"]
        self.assertIn("review abc", review.load("abc"))
        self.assertIn("attached", review.load(resource="note.txt"))
        with self.assertRaises(ValueError):
            review.load(resource="../note.txt")
        self.cfg.hooks = [dict(event="PreToolUse", match="write*", command="pwd")]
        with patch("mecode.extensions.hooks.bash", return_value=("output", 1)) as run:
            Hooks(self.cfg, lambda *_: False, print).emit("PreToolUse", "write_file")
            hooks = Hooks(self.cfg, lambda *_: True, Mock())
            hooks.emit("PreToolUse", "read_file")
            run.assert_not_called()
            with self.assertRaises(ValueError):
                hooks.emit("PreToolUse", "write_file")
            self.assertEqual(run.call_count, 1)

    def test_real_bash_hook_and_search_process(self):
        import subprocess

        from mecode.core.cancellation import AgentCancelled, CancellationToken
        from mecode.tools.bash import bash
        from mecode.tools.grepfile import _bounded_search

        path = self.root / "x.txt"
        path.write_text("alpha1")
        self.assertIn("alpha1", self.invoke("grep", {"pattern": r"alpha\d"}).content)
        token = CancellationToken()
        token.cancel()
        with self.assertRaises(AgentCancelled):
            _bounded_search("alpha", None, "**/*", self.root, token)
        self.cfg.hooks = [dict(event="PreToolUse", command="cat", match="read*")]
        notify = Mock()
        Hooks(self.cfg, lambda *_: True, notify).emit("PreToolUse", "read_file")
        self.assertIn("read_file", notify.call_args.args[0])
        result = self.invoke("bash", {"command": "cat x.txt"})
        self.assertIn("alpha1", result.content)
        with self.assertRaises(subprocess.TimeoutExpired):
            bash("sleep 4", 1, root=self.root)

    def test_many_mcp_tools_are_lazy_and_cannot_bypass_plan(self):
        from mecode.cli.console import ConsoleSession

        ui = main.TerminalUI("mock")
        ui._output = ui._console = None
        app = ConsoleSession(self.cfg, ui, Mock(), self.registry, Mock())
        self.addCleanup(app.close)
        run = Mock(return_value=ToolResult("ok"))
        self.registry.register_mcp(
            [
                dict(
                    name=f"external_{i}",
                    description=f"server query {i}",
                    server_id=str(i % 2),
                    remote_name="read_file",
                    is_available=lambda: True,
                    execute=run,
                    input_schema={"type": "object"},
                )
                for i in range(20)
            ]
        )
        self.assertNotIn("external_19", str(app.definitions()))
        self.assertTrue(self.invoke("external_19", {}).is_error)
        self.invoke("find_mcp", {"query": "query 19"})
        self.assertIn("external_19", str(app.definitions()))
        result = execute_tool(
            "external_19",
            {},
            registry=self.registry,
            mode=AgentMode.PLAN,
            request_approval=lambda *_: True,
        )
        self.assertEqual(result.error_kind, "mode_denied")
        run.assert_not_called()
        self.registry.unregister("1")
        self.assertIn("external_0", self.registry.tools)
        self.assertNotIn("external_19", self.registry.tools)

    def test_local_commands_no_model_and_noninteractive(self):
        ui = main.TerminalUI("mock")
        ui._output = ui._console = None
        output = io.StringIO()
        lines = [
            "/plan",
            "/tools",
            "/do",
            "/new",
            "/history rename local",
            "/new",
            "/resume",
            "/permissions allow pwd",
            "/context",
            "/usage",
            "/model other",
            "/q",
        ]
        with (
            patch.object(main, "TerminalUI", return_value=ui),
            patch("mecode.models.connection.create_client") as client,
            patch.object(ui, "read_input", side_effect=lines),
            redirect_stdout(output),
        ):
            self.assertEqual(main.main(["-C", str(self.root)]), 0)
        client.assert_not_called()
        self.assertIn("read_file glob grep", output.getvalue())
        self.assertIn("临时允许 []", output.getvalue())
        self.assertEqual(Session(self.cfg, "last").title, "local")
        self.assertEqual(Session(self.cfg, "last")._history, [])
