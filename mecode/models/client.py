"""向 DeepSeek 发送对话请求并提取回复文本。"""

import json
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from threading import Event, Thread

from anthropic import (
    Anthropic,
)
from anthropic import (
    APIConnectionError as AnthropicAPIConnectionError,
)
from anthropic import (
    APIError as AnthropicAPIError,
)
from anthropic import (
    APITimeoutError as AnthropicAPITimeoutError,
)
from anthropic import (
    AuthenticationError as AnthropicAuthenticationError,
)
from anthropic import (
    omit as anthropic_omit,
)
from httpx2 import ReadTimeout, TransportError
from openai import (
    APIConnectionError as OpenAIAPIConnectionError,
)
from openai import (
    APIError as OpenAIAPIError,
)
from openai import (
    APITimeoutError as OpenAIAPITimeoutError,
)
from openai import (
    AuthenticationError as OpenAIAuthenticationError,
)
from openai import (
    OpenAI,
    omit,
)

from mecode.config import DEEPSEEK_BASE_URL, MODEL_NAME
from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import RequestUsageTracker, StreamEnd, TextDelta, TokenUsage, ToolCall


class LLMError(Exception):
    pass


class OpenAIClientError(LLMError):
    pass


class AnthropicClientError(LLMError):
    pass


@contextmanager
def open_stream(create, token, **kwargs):
    """仅在取得流之前重试一次明确的限流或暂时不可用。绝不重放半条流。"""
    for attempt in range(2):
        token.raise_if_cancelled()
        try:
            manager = create(**kwargs)
            break
        except (OpenAIAPIError, AnthropicAPIError) as exc:
            if getattr(exc, "status_code", None) not in (429, 503) or attempt:
                if getattr(exc, "status_code", None) == 429:
                    raise LLMError("服务限流，请稍后再试") from exc
                raise
            token.wait(0.5)

    with manager as stream:
        # 同步 SDK 在 next() 内可能阻塞。尝试关闭流，底层连接仍有读取超时兜底。
        done = Event()

        def watch():
            while not done.wait(0.05):
                if token.is_cancelled:
                    try:
                        stream.close()
                    except Exception:
                        return
                    return

        listener = Thread(target=watch, name="MeCode-stream")
        listener.start()
        try:
            yield stream
        except Exception:
            token.raise_if_cancelled()
            raise
        finally:
            done.set()
            listener.join()


class OpenAIClient:
    def __init__(self, api_key: str | None, settings=None) -> None:
        self.model = settings.model if settings else MODEL_NAME
        self.settings = settings
        options = dict(timeout=settings.timeout, max_retries=0) if settings else {}
        base = settings.base_url if settings else DEEPSEEK_BASE_URL
        api_key = (api_key or "").strip()
        if not api_key:
            raise OpenAIClientError("请先设置环境变量 DEEPSEEK_API_KEY。")
        self.client = OpenAI(
            api_key=api_key,
            base_url=base,
            **options,
        )

    def stream_answer(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        cancel_token: CancellationToken | None = None,
        usage_tracker: RequestUsageTracker | None = None,
    ) -> Iterator[TextDelta | StreamEnd | ToolCall]:
        if cancel_token is None:
            cancel_token = CancellationToken()
        if usage_tracker is None:
            usage_tracker = RequestUsageTracker()

        finish_reason = None
        has_text = False
        pending_calls: dict[int, dict[str, str]] = {}
        thinking_content = []

        try:
            cancel_token.raise_if_cancelled()
            settings = getattr(self, "settings", None)
            with open_stream(
                self.client.chat.completions.create,
                cancel_token,
                max_tokens=settings.reserve if settings else 4096,
                model=self.model,
                messages=messages,
                tools=tools if tools is not None else omit,
                stream=True,
                reasoning_effort="medium" if not settings or settings.thinking else omit,
                extra_body={"thinking": {"type": "enabled"}}
                if not settings or settings.thinking
                else {},
            ) as stream:
                chunks = iter(stream)
                while True:
                    cancel_token.raise_if_cancelled()  # 消费者收到上一段正文后取消，就不再读取下一事件
                    try:
                        chunk = next(chunks)
                    except StopIteration:
                        break
                    cancel_token.raise_if_cancelled()  # 网络等待期间可能收到取消，刚取到的事件应停止处理。

                    if chunk.usage:
                        usage_tracker.observe(
                            TokenUsage(
                                prompt_tokens=chunk.usage.prompt_tokens,
                                completion_tokens=chunk.usage.completion_tokens,
                                cache_hit_tokens=getattr(
                                    chunk.usage, "prompt_cache_hit_tokens", None
                                ),
                                cache_miss_tokens=getattr(
                                    chunk.usage, "prompt_cache_miss_tokens", None
                                ),
                            ),
                            final=True,
                        )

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
        except (OpenAIAPITimeoutError, ReadTimeout) as exc:
            cancel_token.raise_if_cancelled()
            raise OpenAIClientError("DeepSeek 请求超时，请重试。") from exc
        except (OpenAIAPIConnectionError, TransportError) as exc:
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
        snapshot = usage_tracker.snapshot()
        yield StreamEnd(
            prompt_tokens=snapshot.prompt_tokens,
            completion_tokens=snapshot.completion_tokens,
            reasoning_content=reasoning_content,
            stop_reason=finish_reason,
            cache_hit_tokens=snapshot.cache_hit_tokens,
            cache_miss_tokens=snapshot.cache_miss_tokens,
        )


class AnthropicClient:
    def __init__(self, api_key: str | None, settings=None) -> None:
        self.model = settings.model if settings else MODEL_NAME
        self.settings = settings
        options = dict(timeout=settings.timeout, max_retries=0) if settings else {}
        base = settings.base_url if settings else DEEPSEEK_BASE_URL
        api_key = (api_key or "").strip()
        if not api_key:
            raise AnthropicClientError("请先设置环境变量 DEEPSEEK_API_KEY。")
        self.client = Anthropic(
            api_key=api_key,
            base_url=f"{base.rstrip('/')}/anthropic",
            **options,
        )

    def stream_message(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        system_prompt: str | None = None,
        cancel_token: CancellationToken | None = None,
        usage_tracker: RequestUsageTracker | None = None,
    ) -> Generator[TextDelta, None, tuple[list[dict], StreamEnd]]:
        """流式产出正文，流正常结束后返回完整的助手内容块与用量。"""
        if cancel_token is None:
            cancel_token = CancellationToken()
        if usage_tracker is None:
            usage_tracker = RequestUsageTracker()
        finish_reason = None
        has_text = False
        # 保存协议原始字段，结束事件只覆盖非空值，不与开始事件相加。
        raw_usage: dict[str, int | None] = {
            "input_tokens": None,
            "output_tokens": None,
            "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None,
        }

        def observe_usage(usage: object, *, final: bool = False) -> None:
            for name in raw_usage:
                value = getattr(usage, name, None)
                if value is not None:
                    raw_usage[name] = value

            miss = None
            if (
                raw_usage["input_tokens"] is not None
                and raw_usage["cache_creation_input_tokens"] is not None
            ):
                miss = raw_usage["input_tokens"] + raw_usage["cache_creation_input_tokens"]
            hit = raw_usage["cache_read_input_tokens"]
            total = miss + hit if miss is not None and hit is not None else None
            # 缺失仍为未知；共享 tracker 使断流、取消后的统计仍可被 Agent 读取。
            usage_tracker.observe(
                TokenUsage(
                    prompt_tokens=total,
                    completion_tokens=raw_usage["output_tokens"],
                    cache_hit_tokens=hit,
                    cache_miss_tokens=miss,
                    # start 中的输出 0 只是当时快照；结束事件缺少输出统计时不能视为最终用量。
                ),
                final=final and getattr(usage, "output_tokens", None) is not None,
            )

        saw_message_stop = False
        content_blocks: dict[int, dict] = {}
        open_blocks: set[int] = set()
        tool_input_parts: dict[int, list[str]] = {}

        try:
            # 提前取消时不创建请求；AgentCancelled 不转换为协议错误。
            cancel_token.raise_if_cancelled()
            settings = getattr(self, "settings", None)
            with open_stream(
                self.client.messages.create,
                cancel_token,
                model=self.model,
                messages=messages,
                # 系统提示词作为请求参数发送，不插入或修改对话历史。
                # 未提供系统提示词时，省略该请求字段。
                system=system_prompt if system_prompt is not None else anthropic_omit,
                stream=True,
                max_tokens=settings.reserve if settings else 2048,
                tools=tools if tools is not None else anthropic_omit,
                # Anthropic SDK 需要 budget_tokens，DeepSeek 只读取思考模式的开关。
                thinking={"type": "enabled", "budget_tokens": 1024}
                if tools is not None and (not settings or settings.thinking)
                else anthropic_omit,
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
                        observe_usage(event.message.usage)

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
                                block = content_blocks.setdefault(
                                    event.index, {"type": "text", "text": ""}
                                )
                                block["text"] += fragment
                                if fragment.strip():
                                    has_text = True
                                yield TextDelta(text=fragment)
                        elif delta.type == "input_json_delta":
                            tool_input_parts.setdefault(event.index, []).append(delta.partial_json)
                        elif delta.type in ("thinking_delta", "signature_delta"):
                            block = content_blocks.get(event.index)
                            if block is None or block["type"] != "thinking":
                                raise AnthropicClientError(
                                    "DeepSeek 返回的推理片段缺少对应的 thinking 块。"
                                )
                            # 推理文本与签名属于同一个块，回传时保留原来的顺序与结构。
                            if delta.type == "thinking_delta":
                                block["thinking"] += delta.thinking
                            else:
                                block["signature"] += delta.signature

                    elif event.type == "content_block_stop":
                        open_blocks.discard(event.index)

                    elif event.type == "message_delta":
                        if event.delta.stop_reason is not None:
                            finish_reason = event.delta.stop_reason
                        # 结束事件可能补充输入用量；缺失字段不覆盖已有统计。
                        observe_usage(event.usage, final=event.delta.stop_reason is not None)

                    elif event.type == "message_stop":  # 标记服务端已发送结束事件。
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
            if (
                tools is None
                or not tool_blocks
                or any(
                    not block.get("id")
                    or not block.get("name")
                    or not isinstance(block.get("input"), dict)
                    for block in tool_blocks
                )
            ):
                raise AnthropicClientError(
                    "DeepSeek 返回了不完整的工具调用，或工具参数不是 JSON 对象。"
                )
        elif tool_blocks:
            raise AnthropicClientError("DeepSeek 返回了工具调用，但未以 tool_use 结束。")
        elif not has_text:
            raise AnthropicClientError("DeepSeek 未返回文本回复，可以重试本轮问题。")

        snapshot = usage_tracker.snapshot()
        return content, StreamEnd(
            snapshot.prompt_tokens,
            snapshot.completion_tokens,
            stop_reason=finish_reason,
            cache_hit_tokens=snapshot.cache_hit_tokens,
            cache_miss_tokens=snapshot.cache_miss_tokens,
        )


def create_client(
    api_key: str | None, protocol="openai", settings=None
) -> OpenAIClient | AnthropicClient:
    if protocol == "openai":
        return OpenAIClient(api_key, settings)
    if protocol == "anthropic":
        return AnthropicClient(api_key, settings)

    raise LLMError(f"不支持的协议: {protocol}")
