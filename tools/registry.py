"""按工具名称分发执行，并组装协议所需的工具描述和消息。"""

import json
from typing import Literal

from conversation import ToolResult, ToolCall
from . import TOOLS


def execute_tool(name: str, arguments: dict[str, object]) -> ToolResult:
    if name not in TOOLS:
        return ToolResult(content=f"未知工具: {name}", is_error=True)

    return TOOLS[name]["execute"](arguments)


def execute_tool_call(call: ToolCall) -> ToolResult:
    '''
        ToolCall 中 arguments_json: str 转换为 execute_tool 使用的字典
        然后调用 execute_tool 执行工具，返回 ToolResult
    '''
    try:
        arguments = json.loads(call.arguments_json)
    except json.JSONDecodeError as exc:
        return ToolResult(content="工具参数不是有效的 JSON", is_error=True)

    if isinstance(arguments, dict) is False:
        return ToolResult(content="工具参数必须是 JSON 对象", is_error=True)
    
    results = execute_tool(call.name, arguments)
    return results


def build_tools(protocol: Literal["openai", "anthropic"]) -> list[dict]:
    ret = []
    if protocol not in ("openai", "anthropic"):
        raise ValueError(f"不支持的工具协议：{protocol}")

    for name, tool in TOOLS.items():
        definition = {
            "name": name,
            "description": tool["description"],
        }

        schema = tool["input_schema"]

        if protocol == "openai":
            parts = {
                "type": "function",
                "function": {**definition, "parameters": schema},
            }
            ret.append(parts)
        if protocol == "anthropic":
            parts = {**definition, "input_schema": schema}
            ret.append(parts)
        
    return ret


def build_openai_tool_messages(
    call: ToolCall,
    result: ToolResult,
    assistant_text: str,
    reasoning_content: str,
) -> list[dict[str, object]]:
    '''
        按调用 ID 组装回传消息
    '''
    messages = [
        {
            "role": "assistant",
            "content": assistant_text,
            "reasoning_content": reasoning_content,
            "tool_calls": [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments_json,
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call.call_id,
            "content": result.content,
        },
    ]

    return messages