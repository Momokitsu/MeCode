"""将各协议的回复和工具结果转换为 Agent 使用的统一接口。"""

import json
from collections.abc import Generator
from contextlib import closing

from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import (
    LLMResponse,
    RequestUsageTracker,
    StreamEnd,
    TextDelta,
    ToolCall,
    ToolExecuted,
)
from mecode.models.client import (
    AnthropicClient,
    AnthropicClientError,
    OpenAIClient,
    OpenAIClientError,
)


class OpenAIAdapter:
    def __init__(self, client: OpenAIClient) -> None:
        self.client = client

    def stream_response(
        self,
        messages: list[dict],
        *,
        tools: list[dict],
        system_prompt: str | None = None,
        usage_tracker: RequestUsageTracker | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> Generator[TextDelta, None, LLMResponse]:
        """实时转发正文，流完整结束后返回完整响应。"""
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        stream_end: StreamEnd | None = None
        request_messages = messages

        if usage_tracker is None:
            usage_tracker = RequestUsageTracker()

        if system_prompt is not None:
            request_messages = [
                {"role": "system", "content": system_prompt},
                *messages,
            ]

        with closing(
            self.client.stream_answer(
                request_messages,
                tools=tools,
                cancel_token=cancel_token,
                usage_tracker=usage_tracker,
            )
        ) as stream:
            for event in stream:
                if isinstance(event, TextDelta):  # 同时保存正文和 yield 给调用方。
                    text_parts.append(event.text)
                    yield event
                elif isinstance(event, ToolCall):  # 按顺序加入 tool_calls，不向外 yield。
                    tool_calls.append(event)
                elif isinstance(event, StreamEnd):  # 保存到 stream_end，不向外 yield。
                    stream_end = event

        if stream_end is None:
            raise OpenAIClientError("回复流未正常结束")

        assistant_message: dict = {
            "role": "assistant",
            "content": "".join(text_parts),
            "reasoning_content": stream_end.reasoning_content,
        }
        if tool_calls:  # 有工具时，再加入包含全部调用的 tool_calls 字段。
            assistant_message["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments_json,
                    },
                }
                for call in tool_calls
            ]

        return LLMResponse(
            assistant_message=assistant_message,
            tool_calls=tool_calls,
        )

    def build_result_messages(
        self,
        executions: list[ToolExecuted],
    ) -> list[dict]:
        """按执行结果的顺序，组装全部 tool 消息。"""

        tool_results = [
            {
                "role": "tool",
                "tool_call_id": execution.call.call_id,
                "content": execution.result.content,
            }
            for execution in executions  # 每个 ToolExecuted 转成一条 tool 消息。
        ]

        return tool_results


class AnthropicAdapter:
    def __init__(self, client: AnthropicClient) -> None:
        self.client = client

    def stream_response(
        self,
        messages: list[dict],
        *,
        tools: list[dict],
        system_prompt: str | None = None,
        cancel_token: CancellationToken | None = None,
        usage_tracker: RequestUsageTracker | None = None,
    ) -> Generator[TextDelta, None, LLMResponse]:
        """转发正文，并将完整的 Anthropic 内容块包装为统一响应。"""
        # yield from 同时完成两件事：转发 TextDelta，接收生成器的返回值。
        # 不关闭工具调用，后续 Agent 循环可以继续请求工具。
        # 各层传递同一个 token，SDK 读取点才能观察到本轮的取消请求。
        completed = yield from self.client.stream_message(
            messages,
            tools=tools,
            # Agent 生成共用文本，这里只传递；客户端映射到请求顶层 system。
            system_prompt=system_prompt,
            cancel_token=cancel_token,
            usage_tracker=usage_tracker,
        )
        if completed is None:
            raise AnthropicClientError("回复流未正常结束，缺少完整响应。")
        content, stream_end = completed
        if not isinstance(stream_end, StreamEnd):
            raise AnthropicClientError("回复流未正常结束，缺少 StreamEnd。")

        tool_calls: list[ToolCall] = []
        for block in content:
            if block["type"] != "tool_use":
                continue
            try:
                # 共用执行入口接收 JSON 字符串；原始 input 字典仍保留在内容块中。
                arguments_json = json.dumps(block["input"], ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError, RecursionError) as exc:
                raise AnthropicClientError("DeepSeek 返回的工具参数无法作为 JSON 回传。") from exc
            tool_calls.append(
                ToolCall(
                    name=block["name"],
                    arguments_json=arguments_json,
                    call_id=block["id"],
                )
            )

        # 不根据正文和工具列表重建内容：保留 thinking、signature 及所有块的顺序。
        return LLMResponse(
            assistant_message={"role": "assistant", "content": content},
            tool_calls=tool_calls,
        )

    def build_result_messages(
        self,
        executions: list[ToolExecuted],
    ) -> list[dict]:
        """将全部工具结果放在同一条 user 消息中，通过 ID 与调用配对。"""
        if not executions:
            return []
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": execution.call.call_id,
                        "content": execution.result.content,
                        "is_error": execution.result.is_error,
                    }
                    for execution in executions
                ],
            }
        ]
