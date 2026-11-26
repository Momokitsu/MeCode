'''读取输入，调用客户端，显示回复'''

import json
import os
import sys
from collections.abc import Iterator

from conversation import Conversation, TextDelta, StreamEnd, ToolCall, ToolExecuted
from llm import (
    AnthropicClient,
    AnthropicClientError,
    LLMError,
    OpenAIClient,
    OpenAIClientError,
    create_client,
)
from tools.registry import execute_tool, execute_tool_call, build_tools, build_openai_tool_messages
from terminal_ui import TerminalUI

EXIT_WORDS = {"/exit", "/quit", "/q"}



def _total_tokens(first: int | None, second: int | None) -> int | None:
    if first is None or second is None:
        return None
    return first + second


def stream_openai_turn(
    client: OpenAIClient,
    conversation: Conversation,
    user_text: str,
) -> Iterator[TextDelta | StreamEnd | ToolExecuted]:
    '''
        用 Conversation 组装本轮消息，向调用方逐段产出正文，最后产出 StreamEnd
        整轮成功后，将可用于下一次请求的完整消息保存到 Conversation
    '''
    messages = conversation.messages_for(user_text)
    available_tools = build_tools("openai")
    text_parts: list[str] = []
    first_end = None
    tool_calls: list[ToolCall] = []

    # 正文边收边显示，工具调用先收集，等第一条流完整结束后再执行。
    for event in client.stream_answer(messages, tools=available_tools):
        if isinstance(event, TextDelta):
            # 拼正文
            text_parts.append(event.text)
            yield event
        elif isinstance(event, StreamEnd):
            first_end = event
        elif isinstance(event, ToolCall):
            tool_calls.append(event)

    if first_end is None:
        raise OpenAIClientError("第一条回复流未正常结束。")
    if not tool_calls:
        conversation.record_turn_messages(user_text, [{
            "role": "assistant",
            "content": "".join(text_parts),
            "reasoning_content": first_end.reasoning_content,
        }])
        yield first_end
        return
    # 当前的回传消息只支持一条调用，因此先检查数量，再执行工具。
    if len(tool_calls) > 1:
        raise OpenAIClientError("当前只支持一次工具调用，本轮收到了多条调用。")

    tool_call = tool_calls[0]
    execute_result = execute_tool_call(tool_call)
    yield ToolExecuted(call=tool_call, result=execute_result)
    tool_messages = build_openai_tool_messages(
        call=tool_call,
        result=execute_result,
        assistant_text="".join(text_parts),
        reasoning_content=first_end.reasoning_content,
    )

    # 在原消息末尾追加模型的调用和本地结果，再用第二次流读取最终回复。
    follow_up_messages = [*messages, *tool_messages]
    final_text_parts: list[str] = []
    final_end = None
    # 思考模式仍需要收到上下文和推理文本。第二次请求只让模型总结结果。
    for event in client.stream_answer(follow_up_messages, tools=available_tools, tool_choice="none"):
        if isinstance(event, ToolCall):
            raise OpenAIClientError("回传结果后模型又请求调用工具，本轮已结束。")
        if isinstance(event, StreamEnd):
            final_end = event
        else:
            final_text_parts.append(event.text)
            yield event

    if final_end is None:
        raise OpenAIClientError("工具结果的回复流未正常结束。")

    # 第二条流成功后才写入历史，保留工具调用前后的两条助手消息。
    conversation.record_turn_messages(user_text, [*tool_messages, {
        "role": "assistant",
        "content": "".join(final_text_parts),
        "reasoning_content": final_end.reasoning_content,
    }])
    yield StreamEnd(
        prompt_tokens=_total_tokens(first_end.prompt_tokens, final_end.prompt_tokens),
        completion_tokens=_total_tokens(first_end.completion_tokens, final_end.completion_tokens),
        reasoning_content=final_end.reasoning_content,
    )


def stream_anthropic_turn(
    client: AnthropicClient,
    conversation: Conversation,
    user_text: str,
    *,
    tools: list[dict],
) -> Iterator[TextDelta | StreamEnd | ToolExecuted]:
    '''执行一轮 Anthropic 问答，整轮成功后保存原格式的消息块。'''
    messages = conversation.messages_for(user_text)
    # yield from 一边转发正文，一边取得流结束时返回的完整助手内容块。
    first_content, first_usage = yield from client.stream_message(messages, tools=tools)
    assistant_message = {"role": "assistant", "content": first_content}
    tool_blocks = [block for block in first_content if block["type"] == "tool_use"]

    if not tool_blocks:
        conversation.record_turn_messages(user_text, [assistant_message])
        yield first_usage
        return
    if len(tool_blocks) > 1:
        raise AnthropicClientError("当前只支持一次工具调用，本轮收到了多条调用。")

    tool_block = tool_blocks[0]
    try:
        arguments_json = json.dumps(tool_block["input"], ensure_ascii=False, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise AnthropicClientError("DeepSeek 返回的工具参数无法作为 JSON 回传。") from exc
    call = ToolCall(name=tool_block["name"], arguments_json=arguments_json, call_id=tool_block["id"])
    # 此处的 input 已经是字典，直接复用按名称执行的入口。JSON 字符串供终端显示。
    result = execute_tool(call.name, tool_block["input"])
    yield ToolExecuted(call=call, result=result)

    # Anthropic 把本地执行结果放在紧跟助手调用的 user 消息里，靠 ID 配对。
    result_message = {
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": call.call_id,
            "content": result.content,
            "is_error": result.is_error,
        }],
    }
    final_content, final_usage = yield from client.stream_message(
        [*messages, assistant_message, result_message], tools=tools, allow_tool_call=False
    )

    # 只有第二条流成功才提交历史，包含前后两条助手消息中的 thinking 块。
    final_message = {"role": "assistant", "content": final_content}
    conversation.record_turn_messages(user_text, [assistant_message, result_message, final_message])
    yield StreamEnd(
        prompt_tokens=_total_tokens(first_usage.prompt_tokens, final_usage.prompt_tokens),
        completion_tokens=_total_tokens(first_usage.completion_tokens, final_usage.completion_tokens),
    )


def main() -> int:
    try:
        protocol = os.environ.get("MECODE_PROTOCOL", "openai")
        client = create_client(os.environ.get("DEEPSEEK_API_KEY"), protocol=protocol)
    except LLMError as exc:
        print(exc, file=sys.stderr)
        return 1

    conversation = Conversation()
    ui = TerminalUI(client.model)
    ui.show_banner()

    while True:
        try:
            user_input = ui.read_input().strip()
        except (EOFError, KeyboardInterrupt):
            break 

        if not user_input:
            continue
        if user_input.lower() in EXIT_WORDS:
            print("\n再见")
            break

        try:
            if isinstance(client, OpenAIClient):
                events = stream_openai_turn(client, conversation, user_input)
            else:
                events = stream_anthropic_turn(client, conversation, user_input, tools=build_tools("anthropic"))
            answer, usage = ui.show_reply(user_input, events)
        except LLMError as exc:
            print(flush=True)
            print(exc, file=sys.stderr)
            continue

        ui.show_usage(usage)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
