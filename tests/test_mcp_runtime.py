"""用真实 stdio 子进程验证 MCP；不访问模型和外部网络。"""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.MCP.mcp_config import MCPServerConfig
from mecode.MCP.mcp_runtime import MCPRuntime, MCPRuntimeError, _convert_result

ROOT = Path(__file__).resolve().parents[1]


def alive(pid):
    if os.name == "nt":
        import win32api
        import win32con
        import win32event

        try:
            handle = win32api.OpenProcess(win32con.SYNCHRONIZE, False, pid)
        except Exception:
            return False
        try:
            return win32event.WaitForSingleObject(handle, 0) == win32event.WAIT_TIMEOUT
        finally:
            handle.Close()
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


class MCPRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runtimes = []
        self.helpers = []

    def tearDown(self):
        try:
            for runtime in self.runtimes:
                runtime.close()
                if runtime._thread:
                    self.assertFalse(runtime._thread.is_alive())
            for helper in self.helpers:
                helper.join(5)
                self.assertFalse(helper.is_alive())
            for path in self.root.glob("*.pid"):
                pid = int(path.read_text())
                deadline = time.monotonic() + 3
                while alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.02)
                if alive(pid):
                    # 测试失败也不留下我们创建的等待进程。
                    os.kill(pid, 9)
                    self.fail(f"残留进程：{pid}")
        finally:
            self.temp.cleanup()

    def runtime(self, mode="normal", **changes):
        config = MCPServerConfig(
            server_id="test",
            command=sys.executable,
            args=("-B", "-u", str(ROOT / "tests/fixtures/mcp_server.py"), str(self.root), mode),
            cwd=self.root,
            startup_timeout=10,
            call_timeout=5,
            close_timeout=10,
        )
        runtime = MCPRuntime(replace(config, **changes))
        self.runtimes.append(runtime)
        return runtime

    def cancel_after_marker(self, token, marker="entered"):
        def worker():
            deadline = time.monotonic() + 10
            while not (self.root / marker).exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            token.cancel()

        thread = threading.Thread(target=worker)
        self.helpers.append(thread)
        thread.start()

    def test_discovery_calls_and_snapshot(self):
        runtime = self.runtime()
        tools = runtime.start()
        self.assertEqual(len(tools), 10)
        tools[0]["name"] = "changed"
        self.assertEqual(runtime.call_tool("add", {"a": 2, "b": 3}).content, "5")
        value = {"value": [None, "中文", {"a": True}]}
        self.assertEqual(json.loads(runtime.call_tool("echo", value).content), value)
        self.assertTrue(runtime.is_available)
        with self.assertRaises(RuntimeError):
            runtime.start()
        self.assertTrue(runtime.is_available)
        runtime.close()
        runtime.close()
        self.assertEqual(runtime.call_tool("add", {}).error_kind, "tool_unavailable")
        with self.assertRaises(RuntimeError):
            runtime.start()

    def test_content_and_errors(self):
        runtime = self.runtime()
        runtime.start()
        self.assertEqual(runtime.call_tool("multi_text", {}).content, "第一段\n第二段")
        self.assertIn('"sum": 5', runtime.call_tool("structured", {}).content)
        self.assertEqual(runtime.call_tool("fail", {}).error_kind, "mcp_tool_error")
        result = runtime.call_tool("unsupported", {})
        self.assertEqual(result.error_kind, "unsupported_content")
        self.assertNotIn("AA==", result.content)
        self.assertTrue(runtime.is_available)

    def test_invalid_arguments_not_sent(self):
        runtime = self.runtime()
        runtime.start()
        for arguments in ([1], {1: 2}, {"a": float("nan")}, {"a": (1, 2)}):
            with self.subTest(arguments=arguments):
                self.assertEqual(
                    runtime.call_tool("echo", arguments).error_kind, "invalid_arguments"
                )
        self.assertFalse((self.root / "calls.jsonl").exists())

    def test_cancel_before_call_keeps_connection(self):
        runtime = self.runtime()
        runtime.start()
        token = CancellationToken()
        token.cancel()
        self.assertIn("未执行", runtime.call_tool("echo", {}, cancel_token=token).content)
        self.assertFalse((self.root / "calls.jsonl").exists())
        self.assertTrue(runtime.is_available)

    def test_cancel_during_call(self):
        runtime = self.runtime()
        runtime.start()
        token = CancellationToken()
        self.cancel_after_marker(token)
        result = runtime.call_tool("wait", {}, cancel_token=token)
        self.assertEqual(result.error_kind, "cancelled")
        self.assertIn("状态未知", result.content)
        self.assertFalse(runtime.is_available)
        self.assertEqual(len((self.root / "calls.jsonl").read_text().splitlines()), 1)

    def test_call_timeout(self):
        runtime = self.runtime(call_timeout=0.2)
        runtime.start()
        self.assertEqual(runtime.call_tool("wait", {}).error_kind, "mcp_timeout")
        self.assertFalse(runtime.is_available)
        self.assertEqual(len((self.root / "calls.jsonl").read_text().splitlines()), 1)

    def test_disconnect(self):
        runtime = self.runtime()
        runtime.start()
        self.assertEqual(runtime.call_tool("disconnect", {}).error_kind, "mcp_connection_error")
        self.assertFalse(runtime.is_available)

    def test_idle_disconnect_without_sending_another_call(self):
        runtime = self.runtime("idle_exit")
        runtime.start()
        runtime._thread.join(5)
        self.assertFalse(runtime.is_available)
        self.assertFalse(runtime._thread.is_alive())
        self.assertIn("断开", runtime.failure_reason)
        self.assertFalse((self.root / "calls.jsonl").exists())

    def test_startup_failure(self):
        for mode in ("exit", "duplicate", "cursor"):
            with self.subTest(mode=mode):
                runtime = self.runtime(mode)
                with self.assertRaises(MCPRuntimeError):
                    runtime.start()
                self.assertFalse(runtime.is_available)
                self.assertFalse(runtime._thread.is_alive())
        runtime = self.runtime(command=str(self.root / "missing.exe"))
        with self.assertRaises(MCPRuntimeError):
            runtime.start()

    def test_startup_timeout_and_cancel(self):
        runtime = self.runtime("startup_wait", startup_timeout=0.3)
        with self.assertRaises(MCPRuntimeError):
            runtime.start()
        runtime = self.runtime("startup_wait")
        (self.root / "server.pid").unlink(missing_ok=True)
        token = CancellationToken()
        self.cancel_after_marker(token, "server.pid")
        with self.assertRaises(AgentCancelled):
            runtime.start(cancel_token=token)

    def test_child_process_cleanup(self):
        runtime = self.runtime()
        runtime.start()
        token = CancellationToken()
        self.cancel_after_marker(token, "child.pid")
        self.assertEqual(runtime.call_tool("child", {}, cancel_token=token).error_kind, "cancelled")

    def test_close_before_start(self):
        runtime = self.runtime()
        runtime.close()
        runtime.close()
        with self.assertRaises(RuntimeError):
            runtime.start()

    def test_config_validation(self):
        for changes in (
            {"call_timeout": True},
            {"startup_timeout": float("inf")},
            {"cwd": self.root / "missing"},
            {"command": ""},
            {"env": {"KEY": "value"}, "env_from_host": ("KEY",)},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.runtime(**changes)

    def test_keyboard_interrupt_closes_connection(self):
        runtime = self.runtime()
        runtime.start()

        class InterruptToken(CancellationToken):
            @property
            def is_cancelled(self):
                if threading.current_thread() is threading.main_thread() and marker.exists():
                    raise KeyboardInterrupt
                return False

        marker = self.root / "entered"
        with self.assertRaises(KeyboardInterrupt):
            runtime.call_tool("wait", {}, cancel_token=InterruptToken())
        self.assertFalse(runtime._thread.is_alive())

    def test_completed_result_wins_cancel_race(self):
        runtime = self.runtime()
        runtime.start()
        token = CancellationToken()

        def convert(raw):
            token.cancel()
            return _convert_result(raw)

        with patch("mecode.MCP.mcp_runtime._convert_result", side_effect=convert):
            result = runtime.call_tool("add", {"a": 2, "b": 3}, cancel_token=token)
        self.assertEqual(result.content, "5")
        self.assertFalse(result.is_error)
        self.assertTrue(token.is_cancelled)

    def test_environment_and_config_snapshot(self):
        env = {"MECODE_TEST_EXPLICIT": "original"}
        with patch.dict(
            os.environ, {"MECODE_TEST_HOST": "copied", "MECODE_TEST_PRIVATE": "not forwarded"}
        ):
            runtime = self.runtime(env=env, env_from_host=("MECODE_TEST_HOST",))
            env["MECODE_TEST_EXPLICIT"] = "changed"
            runtime.start()
            result = json.loads(runtime.call_tool("context", {}).content)
        # Windows 子进程的 cwd 可能展开了父进程提供的 8.3 短路径。
        self.assertTrue(self.root.samefile(result["cwd"]), result["cwd"])
        self.assertEqual(result["explicit"], "original")
        self.assertEqual(result["host"], "copied")
        self.assertIsNone(result["private"])

    def test_discovery_timeout(self):
        runtime = self.runtime("list_wait", startup_timeout=2)
        with self.assertRaises(MCPRuntimeError):
            runtime.start()
        self.assertFalse(runtime._thread.is_alive())

    def test_concurrent_call_rejected(self):
        runtime = self.runtime()
        runtime.start()
        with runtime._operation:
            with self.assertRaises(RuntimeError):
                runtime.call_tool("echo", {})
        self.assertFalse((self.root / "calls.jsonl").exists())

    def test_cancel_before_start(self):
        runtime = self.runtime()
        token = CancellationToken()
        token.cancel()
        with self.assertRaises(AgentCancelled):
            runtime.start(cancel_token=token)
        self.assertIsNone(runtime._thread)


if __name__ == "__main__":
    unittest.main()
