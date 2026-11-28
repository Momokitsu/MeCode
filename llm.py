'''向 DeepSeek 发送对话请求并提取回复文本。'''

import json
from collections.abc import Generator, Iterator
from typing import Literal
from httpx2 import ReadTimeout, TransportError
from conversation import TextDelta, StreamEnd, ToolCall, ToolResult
from cancellation import CancellationToken

from openai import APIConnectionError as OpenAIAPIConnectionError, APIError as OpenAIAPIError, APITimeoutError as OpenAIAPITimeoutError, AuthenticationError as OpenAIAuthenticationError, OpenAI, omit
from anthropic import APIConnectionError as AnthropicAPIConnectionError, APIError as AnthropicAPIError, APITimeoutError as AnthropicAPITimeoutError, AuthenticationError as AnthropicAuthenticationError, Anthropic
from anthropic import omit as anthropic_omit


class LLMError(Exception):
    pass


class OpenAIClientError(LLMError):
    pass


class AnthropicClientError(LLMError):
    pass


class OpenAIClient:
    def __init__(self, api_key: str | None) -> None:
        self.model = "deepseek-flash"
        api_key = (api_key or "").strip()
        if not api_key:
            raise OpenAIClientError("请先设置环境变量 DEEPSEEK_API_KEY。")
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )



    def stream_answer(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        tool_choice: Literal["none"] | None = None,
        cancel_token: CancellationToken | None = None
    ) -> Iterator[TextDelta | StreamEnd | ToolCall]:
        if cancel_token is None:
            cancel_token = CancellationToken()
        
        finish_reason = None
        has_text = False
        prompt_tokens = None    
        completion_tokens = None
        pending_calls: dict[int, dict[str, str]] = {}
        thinking_content = []
        
        try:
            cancel_token.raise_if_cancelled()
            with self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools if tools is not None else omit,
                tool_choice=tool_choice if tool_choice is not None else omit,
                stream=True,
                reasoning_effort="medium",
                extra_body={"thinking": {"type": "enabled"}}
            ) as stream:
                chunks = iter(stream)
                while True:
                    cancel_token.raise_if_cancelled() # 消费者收到上一段正文后取消，就不再读取下一事件
                    try:
                        chunk = next(chunks)
                    except StopIteration:
                        break
                    cancel_token.raise_if_cancelled() # 网络等待期间可能收到取消，刚取到的事件应停止处理。

                    if chunk.usage:
                        prompt_tokens = chunk.usage.prompt_tokens
                        completion_tokens = chunk.usage.completion_tokens

                    if not chunk.choices:
                        continue

                    choice = chunk.choices[0]
                    # 读推理内容
                    think = getattr(choice.delta, "reasoning_content", None)
                    if think:
                        thinking_content.append(think)

                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason

                    for part in choice.delta.tool_calls or []:
                        # 同一次调用的片段使用相同的 index。
                        call = pending_calls.setdefault(
                            part.index, {"id": "", "name": "", "arguments": ""}
                        )
                        if part.id:
                            call["id"] = part.id
                        if part.function is None:
                            continue
                        if part.function.name:
                            call["name"] = part.function.name
                        if part.function.arguments:
                            call["arguments"] += part.function.arguments

                    fragment = choice.delta.content
                    if fragment:
                        # strip() 去除开头和结尾的空格。用于判断是否有正文，输出时保留空格和换行。
                        if fragment.strip():
                            has_text = True
                        yield TextDelta(text=fragment)

        except OpenAIAuthenticationError as exc:
            raise OpenAIClientError("DeepSeek 认证失败，请检查 DEEPSEEK_API_KEY。") from exc
        except OpenAIAPITimeoutError as exc:
            cancel_token.raise_if_cancelled()
            raise OpenAIClientError("DeepSeek 请求超时，请重试。") from exc
        except OpenAIAPIConnectionError as exc:
            cancel_token.raise_if_cancelled()
            raise OpenAIClientError("无法连接 DeepSeek，请检查网络或代理设置。") from exc
        except OpenAIAPIError as exc:
            raise OpenAIClientError("DeepSeek 请求失败。") from exc

        # 连接提前关闭也会结束循环，因此要确认服务端发来了 stop。
        # 工具调用成功结束时，服务端发来的结束原因是 tool_calls。
        cancel_token.raise_if_cancelled()
        if finish_reason == "length":
            raise OpenAIClientError("DeepSeek 回复达到长度上限，本轮回复被截断。")
        if finish_reason not in ("stop", "tool_calls"):
            raise OpenAIClientError("DeepSeek 流式回复未正常结束，请重试。")

        if finish_reason == "tool_calls":
            if not pending_calls or any(
                not call["id"] or not call["name"] for call in pending_calls.values()
            ):
                raise OpenAIClientError("DeepSeek 返回的工具调用缺少 ID 或名称，请重试。")
            for index in sorted(pending_calls):
                call = pending_calls[index]
                cancel_token.raise_if_cancelled()
                yield ToolCall(
                    name=call["name"], arguments_json=call["arguments"], call_id=call["id"]
                )
        elif not has_text:
            raise OpenAIClientError("DeepSeek 未返回文本回复，可以重试本轮问题。")

        reasoning_content = "".join(thinking_content)
        
        cancel_token.raise_if_cancelled()
        yield StreamEnd(prompt_tokens=prompt_tokens, 
                        completion_tokens=completion_tokens, 
                        reasoning_content=reasoning_content,
                        stop_reason=finish_reason)


class AnthropicClient:
    def __init__(self, api_key: str | None) -> None:
            self.model = "deepseek-flash"
            api_key = (api_key or "").strip()
            if not api_key:
                raise AnthropicClientError("请先设置环境变量 DEEPSEEK_API_KEY。")
            self.client = Anthropic(
                api_key=api_key,
                base_url="https://api.deepseek.com/anthropic",
            )

    def stream_answer(
        self,
        messages: list[dict],
        *,
        system_prompt: str | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> Iterator[TextDelta | StreamEnd]:
        # 简便文本入口与 Agent 入口使用同一条系统提示词传递路径。
        _, usage = yield from self.stream_message(
            messages, system_prompt=system_prompt, cancel_token=cancel_token
        )
        yield usage

    def stream_message(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        allow_tool_call: bool = True,
        system_prompt: str | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> Generator[TextDelta, None, tuple[list[dict], StreamEnd]]:
        '''流式产出正文，流正常结束后返回完整的助手内容块与用量。'''
        if cancel_token is None:
            cancel_token = CancellationToken()
        finish_reason = None    
        has_text = False        
        prompt_tokens = None    
        completion_tokens = None
        saw_message_stop = False
        content_blocks: dict[int, dict] = {}
        open_blocks: set[int] = set()
        tool_input_parts: dict[int, list[str]] = {}

        try:
            # 提前取消时不创建请求；AgentCancelled 不转换为协议错误。
            cancel_token.raise_if_cancelled()
            with self.client.messages.create(
                model=self.model,
                messages=messages,
                # 系统提示词作为请求参数发送，不插入或修改对话历史。
                # None 表示省略该字段，保留尚未传入提示词的旧调用方式。
                system=system_prompt if system_prompt is not None else anthropic_omit,
                stream=True,
                max_tokens=2048,
                tools=tools if tools is not None else anthropic_omit,
                tool_choice=anthropic_omit if allow_tool_call else {"type": "none"},
                # Anthropic SDK 需要 budget_tokens，DeepSeek 只读取思考模式的开关。
                thinking={"type": "enabled", "budget_tokens": 1024} if tools is not None else anthropic_omit,
            ) as stream:
                events = iter(stream)
                while True:
                    # 必须先检查再 next，避免在正文 yield 恢复后仍等待下一个事件。
                    cancel_token.raise_if_cancelled()
                    try:
                        event = next(events)
                    except StopIteration:
                        break
                    # next 等待期间也可能收到取消信号，丢弃此时取到的事件。
                    cancel_token.raise_if_cancelled()
                    if event.type == "message_start":
                        # 标准事件在开始时提供输入用量，包含缓存命中和缓存创建部分。
                        usage = event.message.usage
                        if usage.input_tokens is not None:
                            prompt_tokens = usage.input_tokens + (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0)
                        completion_tokens = usage.output_tokens

                    elif event.type == "content_block_start":
                        block = event.content_block.to_dict()
                        content_blocks[event.index] = block
                        open_blocks.add(event.index)
                        if block["type"] == "text" and block["text"]:
                            has_text = has_text or bool(block["text"].strip())
                            yield TextDelta(text=block["text"])

                    elif event.type == "content_block_delta":
                        delta = event.delta
                        if delta.type == "text_delta":
                            fragment = delta.text
                            if fragment:
                                block = content_blocks.setdefault(event.index, {"type": "text", "text": ""})
                                block["text"] += fragment
                                if fragment.strip():
                                    has_text = True
                                yield TextDelta(text=fragment)
                        elif delta.type == "input_json_delta":
                            tool_input_parts.setdefault(event.index, []).append(delta.partial_json)
                        elif delta.type in ("thinking_delta", "signature_delta"):
                            block = content_blocks.get(event.index)
                            if block is None or block["type"] != "thinking":
                                raise AnthropicClientError("DeepSeek 返回的推理片段缺少对应的 thinking 块。")
                            # 推理文本与签名属于同一个块，回传时保留原来的顺序与结构。
                            if delta.type == "thinking_delta":
                                block["thinking"] += delta.thinking
                            else:
                                block["signature"] += delta.signature

                    elif event.type == "content_block_stop":
                        open_blocks.discard(event.index)

                    elif event.type == "message_delta":
                        finish_reason = event.delta.stop_reason
                        if event.usage.input_tokens is not None:
                            prompt_tokens = event.usage.input_tokens + (event.usage.cache_read_input_tokens or 0) + (event.usage.cache_creation_input_tokens or 0)
                        # 兼容结束事件补充输入用量；缺失的字段不覆盖已取得的值。
                        if event.usage.output_tokens is not None:
                            completion_tokens = event.usage.output_tokens

                    elif event.type == "message_stop": #	标记服务端已发送结束事件。
                        saw_message_stop = True
        except AnthropicAuthenticationError as exc:
            raise AnthropicClientError("DeepSeek 认证失败，请检查 DEEPSEEK_API_KEY。") from exc
        except (AnthropicAPITimeoutError, ReadTimeout) as exc:
            # 网络等待结束时若已有取消请求，按取消退出，而不是报告超时。
            cancel_token.raise_if_cancelled()
            raise AnthropicClientError("DeepSeek 请求超时，请重试。") from exc
        except (AnthropicAPIConnectionError, TransportError) as exc:
            cancel_token.raise_if_cancelled()
            raise AnthropicClientError("无法连接 DeepSeek，请检查网络或代理设置。") from exc
        except AnthropicAPIError as exc:
            raise AnthropicClientError("DeepSeek 请求失败。") from exc

        # 同步迭代正常结束时也检查一次；离开 with 后流资源已经关闭。
        cancel_token.raise_if_cancelled()
        # 连接提前关闭也会结束循环，因此要确认服务端发来了 stop。
        if finish_reason == "max_tokens":
            raise AnthropicClientError("DeepSeek 回复达到长度上限，本轮回复被截断。")
        if not saw_message_stop or open_blocks or finish_reason not in ("end_turn", "tool_use"):
            raise AnthropicClientError("DeepSeek 流式回复未正常结束，请重试。")

        # 参数片段拼完再解析，回传的 tool_use.input 必须是 JSON 对象。
        for index, parts in tool_input_parts.items():
            block = content_blocks.get(index)
            if block is None or block["type"] != "tool_use":
                raise AnthropicClientError("DeepSeek 返回的工具参数缺少对应的工具调用。")
            arguments_json = "".join(parts)
            if arguments_json:
                try:
                    block["input"] = json.loads(arguments_json)
                except (ValueError, RecursionError) as exc:
                    raise AnthropicClientError("DeepSeek 返回的工具参数不是有效的 JSON。") from exc

        content = [block for _, block in sorted(content_blocks.items())]
        tool_blocks = [block for block in content if block["type"] == "tool_use"]
        if finish_reason == "tool_use":
            if not allow_tool_call:
                raise AnthropicClientError("回传结果后模型又请求调用工具，本轮已结束。")
            if tools is None or not tool_blocks or any(
                not block.get("id") or not block.get("name") or not isinstance(block.get("input"), dict)
                for block in tool_blocks
            ):
                raise AnthropicClientError("DeepSeek 返回了不完整的工具调用，或工具参数不是 JSON 对象。")
        elif tool_blocks:
            raise AnthropicClientError("DeepSeek 返回了工具调用，但未以 tool_use 结束。")
        elif not has_text:
            raise AnthropicClientError("DeepSeek 未返回文本回复，可以重试本轮问题。")

        return content, StreamEnd(
            prompt_tokens, completion_tokens, stop_reason=finish_reason
        )


def create_client(api_key: str | None, protocol="openai") -> OpenAIClient | AnthropicClient:
    if protocol == "openai":
        return OpenAIClient(api_key)
    if protocol == "anthropic":
        return AnthropicClient(api_key)
    
    raise LLMError(f"不支持的协议: {protocol}")
