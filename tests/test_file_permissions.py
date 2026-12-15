"""文件审批回归：仅操作项目内临时目录，不调用模型 API。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_approval import FakeClient

from mecode.core import agent
from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.core.conversation import AgentMode, Conversation, ToolCall
from mecode.core.prompts import ModeState
from mecode.models.adapters import AnthropicAdapter, OpenAIAdapter
from mecode.permissions import PermissionDecision
from mecode.tools import registry


class FileApprovalChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            prefix=".approval-check-", dir=Path(__file__).absolute().parents[1]
        )
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        root_patch = patch.object(registry, "PERMISSION_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def invoke(self, name, args, answer=True, **kwargs):
        approve = Mock(return_value=answer)
        result = registry.execute_tool(name, args, request_approval=approve, **kwargs)
        return result, approve

    def test_actual_create_overwrite_clear_edit_delete(self):
        target = self.root / "new" / "sample.txt"
        for content in ("hello\r\nworld", "replacement", ""):
            result, approve = self.invoke("write_file", {"path": str(target), "content": content})
            self.assertFalse(result.is_error, result.content)
            approve.assert_called_once()
            self.assertEqual(target.read_bytes(), content.encode())
        target.write_bytes(b"hello\r\nworld")
        for old, new, expected in [
            ("world", "Python", b"hello\r\nPython"),
            ("Python", "", b"hello\r\n"),
        ]:
            result, approve = self.invoke(
                "edit_file", {"path": str(target), "old_string": old, "new_string": new}
            )
            self.assertFalse(result.is_error, result.content)
            approve.assert_called_once()
            self.assertEqual(target.read_bytes(), expected)
        self.assertEqual(list(target.parent.glob(".mecode-edit-*")), [])

    def test_deny_cancel_and_missing_callback_leave_files_unchanged(self):
        existing = self.root / "existing.txt"
        existing.write_text("original", encoding="utf-8")
        for name, args in [
            ("write_file", {"path": str(self.root / "missing" / "new.txt"), "content": "new"}),
            ("write_file", {"path": str(existing), "content": ""}),
            ("edit_file", {"path": str(existing), "old_string": "original", "new_string": ""}),
        ]:
            for action in ("deny", "cancel", "interrupt", "missing"):
                with self.subTest(name=name, action=action):
                    token = CancellationToken()
                    started = Mock()

                    def approve(*args):
                        if action == "cancel":
                            token.cancel()
                            return True
                        if action == "interrupt":
                            raise KeyboardInterrupt()
                        return False

                    kwargs = dict(
                        cancel_token=token,
                        on_execute=started,
                        request_approval=None if action == "missing" else approve,
                    )
                    if action in ("cancel", "interrupt"):
                        with self.assertRaises(
                            AgentCancelled if action == "cancel" else KeyboardInterrupt
                        ):
                            registry.execute_tool(name, args, **kwargs)
                    else:
                        result = registry.execute_tool(name, args, **kwargs)
                        self.assertEqual(result.error_kind, "permission_denied")
                    started.assert_not_called()
                    self.assertEqual(existing.read_text(), "original")
                    self.assertFalse((self.root / "missing").exists())

    def test_invalid_plan_and_outside_never_ask(self):
        cases = [
            ("write_file", {"path": str(self.root / "x")}, AgentMode.DEFAULT),
            ("write_file", {"path": str(self.root / "x"), "content": 3}, AgentMode.DEFAULT),
            (
                "edit_file",
                {"path": str(self.root / "x"), "old_string": "", "new_string": ""},
                AgentMode.DEFAULT,
            ),
            ("write_file", {"path": str(self.root / "x"), "content": "x"}, AgentMode.PLAN),
            (
                "write_file",
                {"path": str(self.root.parent / "outside-must-not-exist.txt"), "content": "x"},
                AgentMode.DEFAULT,
            ),
        ]
        for name, args, mode in cases:
            result, approve = self.invoke(name, args, mode=mode)
            self.assertTrue(result.is_error)
            approve.assert_not_called()

    def test_path_recheck_and_parameter_copy(self):
        allow = PermissionDecision("allow", "mock")
        deny = PermissionDecision("deny", "target changed")
        for name in ("write_file", "edit_file"):
            args = {
                "path": str(self.root / "x"),
                "content": "ok",
                "old_string": "a",
                "new_string": "b",
            }
            started = Mock()
            with (
                patch.object(registry, "check_path_permission", side_effect=[allow, deny]) as check,
                patch.dict(registry.TOOLS[name], execute=Mock()),
            ):
                result, approve = self.invoke(name, args, on_execute=started)
                self.assertEqual(result.error_kind, "permission_denied")
                self.assertEqual(check.call_count, 2)
                approve.assert_called_once()
                started.assert_not_called()
                registry.TOOLS[name]["execute"].assert_not_called()
        target = self.root / "copy.txt"
        args = {"path": str(target), "content": "approved"}

        def mutate(name, received, reason):
            received["content"] = "changed by callback"
            return True

        result = registry.execute_tool("write_file", args, request_approval=mutate)
        self.assertFalse(result.is_error, result.content)
        self.assertEqual(target.read_text(), "approved")

    def test_cancel_inside_write_and_before_replace(self):
        target = self.root / "newdir" / "new.txt"
        token = CancellationToken()
        original_mkdir = Path.mkdir

        def mkdir_then_cancel(path, *args, **kwargs):
            result = original_mkdir(path, *args, **kwargs)
            token.cancel()
            return result

        with patch.object(Path, "mkdir", mkdir_then_cancel):
            with self.assertRaises(AgentCancelled):
                registry.TOOLS["write_file"]["execute"](
                    {"path": str(target), "content": "new"}, cancel_token=token
                )
        self.assertTrue(target.parent.exists())
        self.assertFalse(target.exists())
        target.write_text("original", encoding="utf-8")
        token = CancellationToken()
        original_chmod = Path.chmod

        def chmod_then_cancel(path, *args, **kwargs):
            result = original_chmod(path, *args, **kwargs)
            token.cancel()
            return result

        with patch.object(Path, "chmod", chmod_then_cancel):
            with self.assertRaises(AgentCancelled):
                registry.TOOLS["edit_file"]["execute"](
                    {"path": str(target), "old_string": "original", "new_string": "changed"},
                    cancel_token=token,
                )
        self.assertEqual(target.read_text(), "original")
        self.assertEqual(list(target.parent.glob(".mecode-edit-*")), [])

    def test_nonunique_edit_keeps_original(self):
        target = self.root / "unique.txt"
        target.write_text("aaa", encoding="utf-8")
        for old in ("missing", "aa"):
            result, approve = self.invoke(
                "edit_file", {"path": str(target), "old_string": old, "new_string": "x"}
            )
            self.assertTrue(result.is_error)
            self.assertEqual(target.read_text(), "aaa")

    def test_protocol_file_history(self):
        for adapter_type in (OpenAIAdapter, AnthropicAdapter):
            for action in ("allow", "deny", "cancel"):
                with self.subTest(protocol=adapter_type.__name__, action=action):
                    target = self.root / "history.txt"
                    target.write_text("old", encoding="utf-8")
                    calls = [
                        ToolCall(
                            "write_file",
                            json.dumps({"path": str(target), "content": "new"}),
                            "write",
                        ),
                        ToolCall(
                            "edit_file",
                            json.dumps(
                                {"path": str(target), "old_string": "new", "new_string": "edited"}
                            ),
                            "edit",
                        ),
                    ]
                    client = FakeClient(calls)
                    conversation = Conversation()
                    token = CancellationToken()

                    def approve(*args):
                        if action == "cancel":
                            token.cancel()
                        return action != "deny"

                    with (
                        patch.object(agent, "detect_environment", return_value={}),
                        patch.object(agent, "render_environment_context", return_value="mock"),
                    ):
                        events = list(
                            agent.stream_agent_turn(
                                adapter_type(client),
                                conversation,
                                "mock",
                                tools=[],
                                session_context=(),
                                mode_state=ModeState(),
                                cancel_token=token,
                                request_approval=approve,
                            )
                        )
                    self.assertEqual(target.read_text(), "edited" if action == "allow" else "old")
                    self.assertEqual(
                        events[-1].usage.total.prompt_tokens, 10 if action == "cancel" else 20
                    )
                    history = conversation._history
                    if adapter_type is OpenAIAdapter:
                        results = [m for m in history if m["role"] == "tool"]
                        self.assertEqual([m["tool_call_id"] for m in results], ["write", "edit"])
                    else:
                        results = [
                            m
                            for m in history
                            if m["role"] == "user" and isinstance(m["content"], list)
                        ][0]["content"]
                        self.assertEqual([m["tool_use_id"] for m in results], ["write", "edit"])
                    if action == "cancel":
                        self.assertTrue(all("未执行" in m["content"] for m in results))


if __name__ == "__main__":
    unittest.main(verbosity=2)
