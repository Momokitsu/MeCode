"""真实 stdio 演示服务 + 模拟模型流和键盘，验证完整对话路径。"""

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from mecode.cli import app as main
from mecode.cli.terminal import TerminalUI
from mecode.core import agent
from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.core.conversation import (
    AgentMode,
    Conversation,
    StreamEnd,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolResult,
    UsageUpdated,
)
from mecode.core.prompts import ModeState
from mecode.MCP.mcp_config import MCPServerConfig
from mecode.MCP.mcp_runtime import MCPRuntimeError
from mecode.MCP.mcp_tools import adapt_tools, model_name
from mecode.models.adapters import AnthropicAdapter, OpenAIAdapter
from mecode.models.client import OpenAIClient
from mecode.tools import TOOLS
from mecode.tools.registry import ToolRegistry, build_tools, execute_tool, execute_tool_call

ROOT = Path(__file__).resolve().parents[1]

DEMO = MCPServerConfig(
    "demo", sys.executable, ("-B", "-u", str(ROOT / "mecode/MCP/demo_server.py"))
)
SCHEMA = {
    "type": "object",
    "required": ["n"],
    "additionalProperties": False,
    "properties": {"n": {"type": ["integer", "null"], "minimum": 1}},
}


def register(runtime, names=("read_file",)):
    definitions = [
        {"name": name, "inputSchema": SCHEMA, "annotations": {"readOnlyHint": True}}
        for name in names
    ]
    tools, skipped = adapt_tools(runtime, definitions)
    assert not skipped
    registry = ToolRegistry()
    registry.register_mcp(tools)
    return registry, [tool["name"] for tool in tools]


class Model:
    model = "mock"

    def __init__(self, calls):
        self.calls = calls
        self.requests = []

    def _record(self, messages, tools, tracker):
        self.requests.append((messages, tools))
        tracker.observe(TokenUsage(10, 2, 4, 6), final=True)
        return len(self.requests) == 1

    def stream_answer(self, messages, *, tools, usage_tracker, **kwargs):
        if self._record(messages, tools, usage_tracker):
            yield from self.calls
        else:
            yield TextDelta("完成")
        yield StreamEnd(10, 2, "保留思考")

    def stream_message(self, messages, *, tools, usage_tracker, **kwargs):
        blocks = [
            {"type": "thinking", "thinking": "保留思考", "signature": "sig"},
            {"type": "text", "text": "处理"},
        ]
        if self._record(messages, tools, usage_tracker):
            blocks.extend(
                {
                    "type": "tool_use",
                    "name": c.name,
                    "id": c.call_id,
                    "input": json.loads(c.arguments_json),
                }
                for c in self.calls
            )
        else:
            yield TextDelta("完成")
            blocks.append({"type": "text", "text": "完成"})
        return blocks, StreamEnd(10, 2)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, MECODE_HOME=home))
        self.runtime = Mock(server_id="test", is_available=True)
        self.runtime.call_tool.return_value = ToolResult("ok")
        self.registry, (self.name,) = register(self.runtime)

    def test_alias_and_atomic_registration(self):
        names = ["x.y", "x_y", "x" * 120 + "a", "x" * 120 + "b", "bash"]
        registry, aliases = register(self.runtime, names)
        self.assertEqual(len(set(aliases)), len(names))
        self.assertNotEqual(model_name("other", "bash"), aliases[-1])
        for alias, remote in zip(aliases, names):
            self.assertRegex(alias, r"^[a-zA-Z0-9_-]{1,64}$")
            self.assertNotIn(alias, TOOLS)
            execute_tool(alias, {"n": 1}, registry=registry, request_approval=lambda *_: True)
            self.runtime.call_tool.assert_called_with(remote, {"n": 1}, cancel_token=None)
        with self.assertRaises(ValueError):
            registry.register_mcp([{"name": "partial"}, {"name": "bash"}])
        self.assertNotIn("partial", registry.tools)
        self.assertIs(registry.tools["bash"], TOOLS["bash"])

    def test_schemas_and_mode(self):
        for protocol in ("openai", "anthropic"):
            tools = build_tools(protocol, registry=self.registry)
            tool = tools[-1].get("function", tools[-1])
            self.assertEqual(tool["name"], self.name)
            self.assertEqual(tool["parameters" if protocol == "openai" else "input_schema"], SCHEMA)
            self.assertNotIn("execute", tool)
            plan = build_tools(protocol, AgentMode.PLAN, registry=self.registry)
            self.assertEqual(
                {t.get("function", t)["name"] for t in plan}, {"read_file", "glob", "grep"}
            )
        approve = Mock(return_value=True)
        result = execute_tool_call(
            ToolCall(self.name, "{", "id"),
            mode=AgentMode.PLAN,
            registry=self.registry,
            request_approval=approve,
        )
        self.assertEqual(result.error_kind, "mode_denied")
        for args in (
            {},
            {"n": "1"},
            {"n": 0},
            {"n": True},
            {"n": 1, "extra": 2},
            {"n": float("nan")},
        ):
            result = execute_tool(self.name, args, registry=self.registry, request_approval=approve)
            self.assertEqual(result.error_kind, "invalid_arguments")
        approve.assert_not_called()
        self.runtime.call_tool.assert_not_called()
        for answer in (None, False, "yes"):
            callback = None if answer is None else Mock(return_value=answer)
            result = execute_tool(
                self.name, {"n": 1}, registry=self.registry, request_approval=callback
            )
            self.assertEqual(result.error_kind, "permission_denied")
        self.runtime.call_tool.assert_not_called()

        def approve_copy(name, args, reason):
            args["n"] = 100
            return True

        execute_tool(self.name, {"n": None}, registry=self.registry, request_approval=approve_copy)
        self.runtime.call_tool.assert_called_once_with("read_file", {"n": None}, cancel_token=None)

    def test_incompatible_schemas_and_tasks_skipped(self):
        bad = [
            {"inputSchema": {"type": "array"}},
            {"inputSchema": {"type": "object", "required": 1}},
            {"inputSchema": {"type": "object", "$ref": "https://example.invalid/schema"}},
            {"outputSchema": {"type": "object", "properties": {"x": {"$ref": "file:///missing"}}}},
            {"execution": {"taskSupport": "required"}},
        ]
        definitions = [
            dict({"name": str(i), "inputSchema": SCHEMA}, **entry) for i, entry in enumerate(bad)
        ]
        tools, skipped = adapt_tools(
            self.runtime, definitions + [{"name": "ok", "inputSchema": SCHEMA}]
        )
        self.assertEqual(len(skipped), len(bad))
        self.assertEqual([tool["remote_name"] for tool in tools], ["ok"])

    def test_approval_disconnect_and_scheduling(self):
        calls = [
            ToolCall(name, "{}", str(i))
            for i, name in enumerate(["read_file", "grep", self.name, self.name, "glob"])
        ]
        batches = agent.partition_tool_calls(calls, registry=self.registry)
        self.assertEqual(
            [(b.concurrent, len(b.calls)) for b in batches],
            [(True, 2), (False, 1), (False, 1), (True, 1)],
        )

        def disconnect(*_):
            self.runtime.is_available = False
            return True

        started = Mock()
        result = execute_tool(
            self.name,
            {"n": 1},
            registry=self.registry,
            request_approval=disconnect,
            on_execute=started,
        )
        self.assertEqual(result.error_kind, "tool_unavailable")
        started.assert_not_called()
        self.runtime.call_tool.assert_not_called()

    def test_both_protocols_history_cancel_and_disconnect(self):
        calls = [ToolCall(self.name, '{"n":1}', str(i)) for i in range(2)]
        for protocol, adapter in (("openai", OpenAIAdapter), ("anthropic", AnthropicAdapter)):
            for action in ("deny", "cancel_approval", "cancel_call", "disconnect", "interrupt"):
                with self.subTest(protocol=protocol, action=action):
                    model, history, token = Model(calls), Conversation(), CancellationToken()
                    self.runtime.is_available = True
                    self.runtime.call_tool.reset_mock()

                    def approve(*_):
                        if action == "cancel_approval":
                            token.cancel()
                        return action != "deny"

                    def invoke(*_, **kwargs):
                        if action == "interrupt":
                            raise KeyboardInterrupt
                        self.runtime.is_available = False
                        if action == "cancel_call":
                            token.cancel()
                            return ToolResult("状态未知", True, "cancelled")
                        return ToolResult("连接中断", True, "mcp_connection_error")

                    self.runtime.call_tool.side_effect = invoke
                    events = []
                    with (
                        patch.object(agent, "detect_environment"),
                        patch.object(agent, "render_environment_context", return_value="mock"),
                    ):
                        stream = agent.stream_agent_turn(
                            adapter(model),
                            history,
                            "mock",
                            session_context=(),
                            mode_state=ModeState(),
                            tools=lambda: build_tools(protocol, registry=self.registry),
                            registry=self.registry,
                            request_approval=approve,
                            cancel_token=token,
                            max_consecutive_unknown=1,
                        )
                        if action == "interrupt":
                            with self.assertRaises(KeyboardInterrupt):
                                events.extend(stream)
                        else:
                            events.extend(stream)
                    count = 2 if action in ("deny", "disconnect") else 1
                    self.assertEqual(len(model.requests), count)
                    reports = [event.usage for event in events if isinstance(event, UsageUpdated)]
                    self.assertEqual(len(reports), count)
                    self.assertEqual(reports[-1].total.prompt_tokens, count * 10)
                    if action == "disconnect":
                        self.assertEqual(len(model.requests[-1][1]), len(TOOLS))
                    self.assertEqual(
                        self.runtime.call_tool.call_count,
                        int(action not in ("deny", "cancel_approval")),
                    )
                    messages = history.messages_for("next")
                    assistant = messages[1]
                    if protocol == "openai":
                        results = messages[2:4]
                        self.assertEqual(assistant["reasoning_content"], "保留思考")
                        self.assertEqual([t["id"] for t in assistant["tool_calls"]], ["0", "1"])
                        self.assertEqual([r["tool_call_id"] for r in results], ["0", "1"])
                    else:
                        blocks = assistant["content"]
                        self.assertEqual(
                            [b["type"] for b in blocks],
                            ["thinking", "text", "tool_use", "tool_use"],
                        )
                        self.assertEqual(blocks[0]["signature"], "sig")
                        results = messages[2]["content"]
                        self.assertEqual([r["tool_use_id"] for r in results], ["0", "1"])
                        self.assertTrue(all(r["is_error"] for r in results))
                    if count == 1:
                        self.assertIn(
                            "未执行" if action == "cancel_approval" else "状态未知",
                            results[0]["content"],
                        )
                        self.assertIn("未执行", results[1]["content"])

    def test_main_with_real_demo_and_mock_streams(self):
        for protocol in ("openai", "anthropic"):
            calls = [
                ToolCall(model_name("demo", "add"), '{"a": 2, "b": 3}', "add_id"),
                ToolCall(model_name("demo", "wait"), '{"seconds": 0}', "bad_id"),
            ]
            model = Model(calls)
            ui = TerminalUI("mock")
            ui._output = ui._console = None
            with (
                self.subTest(protocol=protocol),
                patch.object(main, "MCP_SERVER", DEMO),
                patch(
                    "mecode.models.connection.OpenAIClient",
                    Model if protocol == "openai" else OpenAIClient,
                ),
                patch.dict(os.environ, MECODE_PROTOCOL=protocol),
                patch("mecode.models.connection.create_client", return_value=model),
                patch.object(main, "TerminalUI", return_value=ui),
                patch.object(ui, "read_input", side_effect=["/plan", "/do", "测试", "/exit"]),
                patch.object(ui, "request_mcp_start", return_value=True) as start,
                patch.object(ui, "request_tool_approval", return_value=True) as approve,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main.main(), 0)
            start.assert_called_once()
            self.assertEqual(
                [c.kwargs["remote_name"] for c in approve.call_args_list], ["add", "wait"]
            )
            self.assertEqual(approve.call_args_list[0].kwargs["server_id"], "demo")
            self.assertEqual(len(model.requests), 2)
            messages = model.requests[1][0]
            if protocol == "openai":
                results = [m for m in messages if m["role"] == "tool"]
            else:
                results = next(
                    m["content"]
                    for m in messages
                    if m["role"] == "user"
                    and isinstance(m["content"], list)
                    and m["content"][0]["type"] == "tool_result"
                )
                self.assertEqual([r["is_error"] for r in results], [False, True])
            self.assertEqual(results[0]["content"].splitlines()[0], "5")
            self.assertIn("MCP 工具执行失败", results[1]["content"])
            self.assertEqual(ui.last_usage.total, TokenUsage(20, 4, 8, 12))
            self.assertFalse(any(t.name == "MeCode-MCP-demo" for t in threading.enumerate()))

    def test_startup_refusal_failure_and_cleanup(self):
        for action in ("deny", "cancel", "fail", "interrupt"):
            ui = TerminalUI("mock")
            ui._output = ui._console = None
            with (
                self.subTest(action=action),
                patch.object(main, "MCP_SERVER", DEMO),
                patch.object(main, "MCPRuntime", autospec=True) as factory,
                patch("mecode.models.connection.create_client", return_value=Mock(model="mock")),
                patch.object(main, "TerminalUI", return_value=ui),
                patch.object(ui, "request_mcp_start", return_value=action != "deny") as approve,
                patch.object(main, "_chat", return_value=0) as chat,
                redirect_stdout(io.StringIO()),
            ):
                if action == "cancel":
                    approve.side_effect = AgentCancelled
                if action == "interrupt":
                    approve.side_effect = KeyboardInterrupt
                factory.return_value.start.side_effect = MCPRuntimeError(
                    "启动失败", phase="startup"
                )
                self.assertEqual(main.main(), 0)
                self.assertEqual(factory.return_value.start.call_count, int(action == "fail"))
                self.assertTrue(factory.return_value.close.called)
                if action == "interrupt":
                    chat.assert_not_called()
                else:
                    self.assertEqual(set(chat.call_args.args[-1].tools), set(TOOLS))

    def test_ui_metadata_and_no_secret_values(self):
        ui = TerminalUI("mock")
        ui._output = None
        token = CancellationToken()
        config = MCPServerConfig("demo", "sample.exe", env={"TEST_KEY": "secret-value"})
        with (
            patch.object(ui, "_read_approval", return_value=True) as read,
            patch.object(ui, "show_status") as show,
        ):
            self.assertFalse(ui.request_mcp_start(config, cancel_token=token))
            read.assert_not_called()
            ui._output = object()
            self.assertTrue(ui.request_mcp_start(config, cancel_token=token))
            self.assertIn("TEST_KEY", show.call_args.args[0])
            self.assertNotIn("secret-value", show.call_args.args[0])
            arguments = {"long": "a" * 900 + "\x1b[2J"}
            self.assertTrue(
                ui.request_tool_approval(
                    self.name,
                    arguments,
                    "mock",
                    cancel_token=token,
                    **self.registry.approval_details(self.name),
                )
            )
            text = show.call_args_list[-2].args[0]
            for part in ("'test'", "'read_file'", repr(arguments)):
                self.assertIn(part, text)
            self.assertNotIn("\x1b", text)
