"""离线审批回归：模拟 SDK、键盘和工具，不请求 API 或运行 Bash。"""

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from prompt_toolkit.input import create_pipe_input

from mecode.cli import app as main
from mecode.cli.terminal import TerminalUI
from mecode.core import agent
from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.core.conversation import (
    AgentMode,
    Conversation,
    LoopComplete,
    StreamEnd,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolResult,
    UsageUpdated,
)
from mecode.core.prompts import ModeState
from mecode.models.adapters import AnthropicAdapter, OpenAIAdapter
from mecode.permissions import PermissionDecision
from mecode.tools import registry


class FakeClient:
    def __init__(self, calls):
        self.calls = calls
        self.requests = 0

    def stream_answer(self, messages, *, usage_tracker, **kwargs):
        self.requests += 1
        usage_tracker.observe(TokenUsage(10, 2, 4, 6), final=True)
        if self.requests == 1:
            yield from self.calls
        else:
            yield TextDelta("完成")
        yield StreamEnd(10, 2, "保留思考")

    def stream_message(self, messages, *, usage_tracker, **kwargs):
        self.requests += 1
        usage_tracker.observe(TokenUsage(10, 2, 4, 6), final=True)
        blocks = [{"type": "thinking", "thinking": "保留思考", "signature": "mock"}]
        if self.requests == 1:
            blocks += [
                dict(type="tool_use", id=c.call_id, name=c.name, input=json.loads(c.arguments_json))
                for c in self.calls
            ]
        else:
            yield TextDelta("完成")
            blocks.append({"type": "text", "text": "完成"})
        return blocks, StreamEnd(10, 2, None)


def call(name="bash", number=1, command="pwd"):
    arguments = {"command": command} if name == "bash" else {"path": str(Path(__file__).resolve())}
    return ToolCall(name, json.dumps(arguments), f"call_{number}")


class ApprovalChecks(unittest.TestCase):
    def test_registry_priority_and_callback(self):
        cases = [
            ((), True, AgentMode.DEFAULT, "pwd", True, 1),
            ((), False, AgentMode.DEFAULT, "pwd", False, 1),
            ((), "yes", AgentMode.DEFAULT, "pwd", False, 1),
            ((), None, AgentMode.DEFAULT, "pwd", False, 0),
            ((("allow", "pwd"),), False, AgentMode.DEFAULT, "pwd", True, 0),
            ((("deny", "pwd"),), True, AgentMode.DEFAULT, "pwd", False, 0),
            ((("allow", "pwd"),), True, AgentMode.PLAN, "pwd", False, 0),
            ((("allow", "rm -rf /"),), True, AgentMode.DEFAULT, "rm -rf /", False, 0),
        ]
        for rules, answer, mode, command, executed, asks in cases:
            with self.subTest(rules=rules, answer=answer, mode=mode):
                approve = Mock(return_value=answer)
                run = Mock(return_value=ToolResult("mock"))
                started = Mock()
                with (
                    patch.object(registry, "BASH_PERMISSION_RULES", rules),
                    patch.dict(registry.TOOLS["bash"], execute=run),
                ):
                    result = registry.execute_tool_call(
                        call(command=command),
                        mode=mode,
                        request_approval=approve if answer is not None else None,
                        on_execute=started,
                    )
                self.assertEqual(run.call_count, int(executed))
                self.assertEqual(started.call_count, int(executed))
                self.assertEqual(approve.call_count, asks)
                self.assertEqual(result.is_error, not executed)

    def test_protocol_history_cancel_usage_and_concurrency(self):
        for adapter_type in (OpenAIAdapter, AnthropicAdapter):
            for action in ("allow", "deny", "cancel", "interrupt", "execute_interrupt"):
                with self.subTest(protocol=adapter_type.__name__, action=action):
                    calls = [
                        call("read_file", 1),
                        call("read_file", 2),
                        call(number=3),
                        call(number=4),
                    ]
                    client = FakeClient(calls)
                    conversation = Conversation()
                    token = CancellationToken()
                    reads = []
                    barrier = threading.Barrier(2)

                    def read(arguments, **kwargs):
                        reads.append(threading.get_ident())
                        barrier.wait(timeout=3)
                        return ToolResult("read mock")

                    def approve(tool_name, arguments, reason):
                        self.assertEqual(threading.get_ident(), threading.main_thread().ident)
                        self.assertEqual(len(reads), 2)
                        if action == "cancel":
                            token.cancel()
                            return True
                        if action == "interrupt":
                            raise KeyboardInterrupt()
                        return action != "deny"

                    run = Mock(return_value=ToolResult("bash mock"))
                    if action == "execute_interrupt":
                        run.side_effect = KeyboardInterrupt()
                    approval = Mock(side_effect=approve)
                    events = []
                    # 本测试验证调度，不依赖宿主机路径解析权限，也不读取真实文件。
                    with (
                        patch.object(
                            registry,
                            "check_path_permission",
                            return_value=PermissionDecision("allow", "mock"),
                        ),
                        patch.object(registry, "BASH_PERMISSION_RULES", ()),
                        patch.dict(registry.TOOLS["bash"], execute=run),
                        patch.dict(registry.TOOLS["read_file"], execute=read),
                        patch.object(agent, "detect_environment", return_value={}),
                        patch.object(agent, "render_environment_context", return_value="mock"),
                    ):
                        stream = agent.stream_agent_turn(
                            adapter_type(client),
                            conversation,
                            "mock",
                            tools=[],
                            session_context=(),
                            cancel_token=token,
                            mode_state=ModeState(),
                            request_approval=approval,
                        )
                        try:
                            for event in stream:
                                events.append(event)
                        except KeyboardInterrupt:
                            self.assertIn(action, ("interrupt", "execute_interrupt"))
                        else:
                            self.assertNotIn(action, ("interrupt", "execute_interrupt"))
                    self.assertEqual(len(set(reads)), 2)
                    normal = action in ("allow", "deny")
                    self.assertEqual(client.requests, 2 if normal else 1)
                    self.assertEqual(approval.call_count, 2 if normal else 1)
                    self.assertEqual(
                        run.call_count,
                        2 if action == "allow" else int(action == "execute_interrupt"),
                    )
                    history = conversation._history
                    if adapter_type is OpenAIAdapter:
                        results = [m for m in history if m["role"] == "tool"]
                        ids = [m["tool_call_id"] for m in results]
                    else:
                        groups = [
                            m["content"]
                            for m in history
                            if m["role"] == "user" and isinstance(m["content"], list)
                        ]
                        self.assertEqual(len(groups), 1)
                        results = groups[0]
                        ids = [m["tool_use_id"] for m in results]
                        if action == "deny":
                            self.assertTrue(results[2]["is_error"])
                    self.assertEqual(ids, [c.call_id for c in calls])
                    self.assertEqual(results[0]["content"], "read mock")
                    if not normal:
                        self.assertIn(
                            "状态未知" if action == "execute_interrupt" else "未执行",
                            results[2]["content"],
                        )
                        self.assertIn("未执行", results[3]["content"])
                    reports = [
                        e.usage for e in events if isinstance(e, (UsageUpdated, LoopComplete))
                    ]
                    self.assertEqual(reports[-1].total.prompt_tokens, 20 if normal else 10)
                    self.assertEqual(reports[-1].total.completion_tokens, 4 if normal else 2)
                    if action == "cancel":
                        self.assertEqual(events[-1].reason, "cancelled")

    def test_ui_keys_and_cleanup(self):
        for keys, expected in [
            ("y", True),
            ("N", False),
            ("\r", False),
            ("xy", True),
            ("\x1b", AgentCancelled),
            ("\x03", KeyboardInterrupt),
            ("y\x03", KeyboardInterrupt),
        ]:
            with self.subTest(keys=repr(keys)), create_pipe_input() as pipe:
                ui = TerminalUI("mock")
                ui._output = object()
                token = CancellationToken()
                pipe.send_text(keys)
                with (
                    patch("mecode.cli.terminal.create_input", return_value=pipe),
                    patch.object(ui, "show_status"),
                ):
                    if isinstance(expected, type):
                        with self.assertRaises(expected):
                            ui.request_tool_approval(
                                "bash", {"command": "pwd"}, "mock", cancel_token=token
                            )
                    else:
                        self.assertIs(
                            ui.request_tool_approval(
                                "bash", {"command": "pwd"}, "mock", cancel_token=token
                            ),
                            expected,
                        )
                self.assertTrue(pipe.closed)

    def test_listener_handoff_and_restore(self):
        ui = TerminalUI("mock")
        ui._output = object()
        token = CancellationToken()
        with (
            create_pipe_input() as first,
            create_pipe_input() as approval,
            create_pipe_input() as resumed,
        ):
            approval.send_text("y")
            with (
                patch("mecode.cli.terminal.create_input", side_effect=[first, approval, resumed]),
                patch.object(ui, "show_status") as status,
            ):
                with ui.watch_cancel(token):
                    self.assertTrue(
                        ui.request_tool_approval(
                            "bash", {"command": "echo \x1b[2J"}, "mock", cancel_token=token
                        )
                    )
                    self.assertTrue(first.closed)
                    self.assertTrue(approval.closed)
                    self.assertFalse(resumed.closed)
                self.assertTrue(resumed.closed)
                self.assertNotIn("\x1b", status.call_args_list[0].args[0])
        self.assertFalse(any(t.name == "MeCode-Esc" for t in threading.enumerate()))
        self.assertIsNone(ui._cancel_watch_stack)

    def test_noninteractive_does_not_read(self):
        ui = TerminalUI("mock")
        ui._output = None
        with patch("mecode.cli.terminal.create_input") as keyboard, redirect_stdout(io.StringIO()):
            self.assertFalse(
                ui.request_tool_approval(
                    "bash", {"command": "pwd"}, "mock", cancel_token=CancellationToken()
                )
            )
        keyboard.assert_not_called()

    def test_main_wiring(self):
        client = FakeClient([call()])
        client.model = "mock"
        ui = TerminalUI("mock")
        ui._output = None
        ui._console = None
        run = Mock(return_value=ToolResult("bash mock"))
        home = self.enterContext(tempfile.TemporaryDirectory())
        with (
            patch("os.environ", {"MECODE_HOME": home}),
            patch("mecode.models.connection.create_client", return_value=client),
            patch.object(main, "TerminalUI", return_value=ui),
            patch.object(ui, "read_input", side_effect=["执行模拟命令", "/exit"]),
            patch.object(ui, "request_tool_approval", return_value=True) as approval,
            patch.object(main, "detect_session_environment", return_value={}),
            patch.object(main, "render_session_environment", return_value="mock"),
            patch.object(agent, "detect_environment", return_value={}),
            patch.object(agent, "render_environment_context", return_value="mock"),
            patch.object(registry, "BASH_PERMISSION_RULES", ()),
            patch.object(main, "BASH_PERMISSION_RULES", ()),
            patch.dict(registry.TOOLS["bash"], execute=run),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main.main(), 0)
        approval.assert_called_once()
        self.assertIsInstance(approval.call_args.kwargs["cancel_token"], CancellationToken)
        run.assert_called_once()
        self.assertEqual(ui.last_usage.total.prompt_tokens, 20)

    def test_ui_external_cancel_and_interrupted_listener_cleanup(self):
        with create_pipe_input() as pipe:
            token = CancellationToken()
            timer = threading.Timer(0.05, token.cancel)
            timer.start()
            try:
                with patch("mecode.cli.terminal.create_input", return_value=pipe):
                    with self.assertRaises(AgentCancelled):
                        TerminalUI("mock")._read_approval(token)
            finally:
                timer.join()
            self.assertTrue(pipe.closed)
        for key, error in [("\x1b", AgentCancelled), ("\x03", KeyboardInterrupt)]:
            with (
                self.subTest(key=repr(key)),
                create_pipe_input() as running,
                create_pipe_input() as approval,
            ):
                ui = TerminalUI("mock")
                ui._output = object()
                token = CancellationToken()
                approval.send_text(key)
                with (
                    patch(
                        "mecode.cli.terminal.create_input", side_effect=[running, approval]
                    ) as factory,
                    patch.object(ui, "show_status"),
                ):
                    with self.assertRaises(error):
                        with ui.watch_cancel(token):
                            ui.request_tool_approval(
                                "bash", {"command": "pwd"}, "mock", cancel_token=token
                            )
                    self.assertEqual(factory.call_count, 2)
                self.assertTrue(running.closed and approval.closed)
                self.assertIsNone(ui._cancel_watch_stack)
                self.assertFalse(any(t.name == "MeCode-Esc" for t in threading.enumerate()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
