"""接口精简回归：使用模拟 SDK 流验证实际客户端、适配器和 UI。"""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

from mecode.cli.terminal import TerminalUI
from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.core.conversation import (
    IterationStarted,
    LoopComplete,
    RequestUsageTracker,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolExecuted,
    ToolResult,
    UsageAccumulator,
    UsageUpdated,
)
from mecode.models.adapters import AnthropicAdapter, OpenAIAdapter
from mecode.models.client import (
    AnthropicClient,
    AnthropicClientError,
    LLMError,
    OpenAIClient,
    OpenAIClientError,
)


def collect(stream):
    chunks = []
    while True:
        try:
            chunks.append(next(stream))
        except StopIteration as end:
            return chunks, end.value


def openai_chunks(reason="tool_calls"):
    delta = NS(
        content="处理",
        reasoning_content="保留思考",
        tool_calls=[
            NS(index=0, id="call_1", function=NS(name="bash", arguments='{"command":"pwd"}')),
        ],
    )
    return [
        NS(usage=None, choices=[NS(delta=delta, finish_reason=None)]),
        NS(
            usage=NS(
                prompt_tokens=10,
                completion_tokens=2,
                prompt_cache_hit_tokens=4,
                prompt_cache_miss_tokens=6,
            ),
            choices=[
                NS(
                    delta=NS(content=None, reasoning_content=None, tool_calls=None),
                    finish_reason=reason,
                )
            ],
        ),
    ]


def anthropic_events(complete=True):
    blocks = [
        {"type": "thinking", "thinking": "保留思考", "signature": "mock-signature"},
        {"type": "text", "text": "处理"},
        {"type": "tool_use", "id": "call_1", "name": "bash", "input": {}},
    ]
    events = [
        NS(
            type="message_start",
            message=NS(
                usage=NS(
                    input_tokens=6,
                    output_tokens=0,
                    cache_read_input_tokens=4,
                    cache_creation_input_tokens=0,
                )
            ),
        )
    ]
    for index, block in enumerate(blocks):
        events.append(
            NS(
                type="content_block_start",
                index=index,
                content_block=NS(to_dict=lambda block=block: dict(block)),
            )
        )
        if block["type"] == "tool_use":
            events.append(
                NS(
                    type="content_block_delta",
                    index=index,
                    delta=NS(type="input_json_delta", partial_json='{"command":"pwd"}'),
                )
            )
        events.append(NS(type="content_block_stop", index=index))
    events.append(
        NS(type="message_delta", delta=NS(stop_reason="tool_use"), usage=NS(output_tokens=2))
    )
    if complete:
        events.append(NS(type="message_stop"))
    return events


def make_adapter(protocol, events):
    # 不调用客户端构造函数，避免真实认证、SDK 初始化和网络请求。
    client_type, adapter_type = (
        (OpenAIClient, OpenAIAdapter)
        if protocol == "openai"
        else (AnthropicClient, AnthropicAdapter)
    )
    client = client_type.__new__(client_type)
    client.model = "mock"
    manager = MagicMock()
    manager.__enter__.return_value = iter(events)
    create = Mock(return_value=manager)
    client.client = (
        NS(chat=NS(completions=NS(create=create)))
        if protocol == "openai"
        else NS(messages=NS(create=create))
    )
    return adapter_type(client), manager


class InterfaceRefactorChecks(unittest.TestCase):
    def test_clients_use_shared_model_and_service_address(self):
        with (
            patch("mecode.models.client.MODEL_NAME", "test-model"),
            patch("mecode.models.client.DEEPSEEK_BASE_URL", "https://example.invalid/"),
            patch("mecode.models.client.OpenAI") as openai_sdk,
            patch("mecode.models.client.Anthropic") as anthropic_sdk,
        ):
            openai_client = OpenAIClient(" mock-key ")
            anthropic_client = AnthropicClient(" mock-key ")
        self.assertEqual(openai_client.model, "test-model")
        self.assertEqual(anthropic_client.model, "test-model")
        openai_sdk.assert_called_once_with(api_key="mock-key", base_url="https://example.invalid/")
        anthropic_sdk.assert_called_once_with(
            api_key="mock-key", base_url="https://example.invalid/anthropic"
        )

    def test_missing_key_does_not_create_sdk_client(self):
        for client_type, sdk, error in [
            (OpenAIClient, "mecode.models.client.OpenAI", OpenAIClientError),
            (AnthropicClient, "mecode.models.client.Anthropic", AnthropicClientError),
        ]:
            for key in (None, "", "   "):
                with self.subTest(client=client_type.__name__, key=key), patch(sdk) as constructor:
                    with self.assertRaises(error):
                        client_type(key)
                    constructor.assert_not_called()

    def test_clients_keep_tools_reasoning_usage_and_close_stream(self):
        for protocol in ("openai", "anthropic"):
            with self.subTest(protocol=protocol):
                events = openai_chunks() if protocol == "openai" else anthropic_events()
                adapter, manager = make_adapter(protocol, events)
                tracker = RequestUsageTracker()
                chunks, response = collect(
                    adapter.stream_response([], tools=[{"mock": True}], usage_tracker=tracker)
                )
                self.assertEqual("".join(c.text for c in chunks), "处理")
                self.assertEqual(response.tool_calls[0].call_id, "call_1")
                self.assertEqual(response.tool_calls[0].name, "bash")
                self.assertEqual(tracker.snapshot(), TokenUsage(10, 2, 4, 6))
                self.assertTrue(tracker.final_received)
                if protocol == "openai":
                    self.assertEqual(response.assistant_message["reasoning_content"], "保留思考")
                    self.assertEqual(response.assistant_message["tool_calls"][0]["id"], "call_1")
                else:
                    blocks = response.assistant_message["content"]
                    self.assertEqual([b["type"] for b in blocks], ["thinking", "text", "tool_use"])
                    self.assertEqual(blocks[0]["signature"], "mock-signature")
                    self.assertEqual(blocks[2]["input"], {"command": "pwd"})
                manager.__exit__.assert_called_once()

    def test_incomplete_stream_is_still_rejected(self):
        for protocol, events, error in [
            ("openai", openai_chunks(None), OpenAIClientError),
            ("openai", openai_chunks("length"), OpenAIClientError),
            ("anthropic", anthropic_events(False), AnthropicClientError),
        ]:
            with self.subTest(protocol=protocol, error=error):
                adapter, manager = make_adapter(protocol, events)
                with self.assertRaises(error):
                    collect(adapter.stream_response([], tools=[{"mock": True}]))
                manager.__exit__.assert_called_once()

    def test_cancel_after_text_closes_sdk_stream(self):
        for protocol in ("openai", "anthropic"):
            with self.subTest(protocol=protocol):
                adapter, manager = make_adapter(
                    protocol, openai_chunks() if protocol == "openai" else anthropic_events()
                )
                token = CancellationToken()
                stream = adapter.stream_response([], tools=[], cancel_token=token)
                self.assertIsInstance(next(stream), TextDelta)
                token.cancel()
                with self.assertRaises(AgentCancelled):
                    next(stream)
                manager.__exit__.assert_called_once()

    def test_ui_displays_each_fragment_once_and_finishes_generator(self):
        report = UsageAccumulator().add(TokenUsage(10, 2, 4, 6), final=True)
        finished = []

        def events():
            try:
                yield IterationStarted(1, 2)
                yield TextDelta("中间正文")
                yield ToolExecuted(ToolCall("bash", "{}", "call_1"), ToolResult("模拟结果"))
                yield IterationStarted(2, 2)
                yield TextDelta("最终正文")
                yield LoopComplete(2, "completed", report)
            finally:
                finished.append(True)

        ui = TerminalUI("mock")
        ui._output = ui._console = None
        output = io.StringIO()
        with redirect_stdout(output):
            returned = ui.show_reply("mock", events())
        self.assertIs(returned, report)
        self.assertEqual(finished, [True])
        for fragment in ("中间正文", "最终正文", "模拟结果"):
            self.assertEqual(output.getvalue().count(fragment), 1)

    def test_retry_only_before_stream_and_interrupt_wait(self):
        import threading

        import httpx2

        from mecode.models.client import OpenAIAPIError, open_stream

        error = OpenAIAPIError("rate", httpx2.Request("POST", "https://example.invalid"), body=None)
        error.status_code = 429
        stream = MagicMock()
        create = Mock(side_effect=[error, stream])
        token = CancellationToken()
        with open_stream(create, token) as live:
            token.cancel()
            for _ in range(50):
                if live.close.called:
                    break
                threading.Event().wait(0.01)
            live.close.assert_called_once()
        self.assertEqual(create.call_count, 2)
        self.assertFalse(any(t.name == "MeCode-stream" for t in threading.enumerate()))

    def test_ui_retains_last_usage_on_error(self):
        report = UsageAccumulator().add(TokenUsage(10, 2, 4, 6), final=True)
        finished = []

        def events():
            try:
                yield UsageUpdated(report)
                yield TextDelta("出错前正文")
                raise LLMError("mock failure")
            finally:
                finished.append(True)

        ui = TerminalUI("mock")
        ui._output = ui._console = None
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(LLMError):
            ui.show_reply("mock", events())
        self.assertIs(ui.last_usage, report)
        self.assertEqual(finished, [True])
        self.assertEqual(output.getvalue().count("出错前正文"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
