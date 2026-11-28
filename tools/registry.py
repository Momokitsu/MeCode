"""按工具名称分发执行，并组装协议所需的工具描述和消息。"""

import json
from typing import Literal

from cancellation import CancellationToken
from conversation import ToolResult, ToolCall, AgentMode
from config import PLAN_ALLOWED_TOOLS
from . import TOOLS


def execute_tool(
    name: str, 
    arguments: dict[str, object],
    cancel_token: CancellationToken | None = None,
    *,
    mode: AgentMode = AgentMode.DEFAULT,
) -> ToolResult:
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    mode = AgentMode(mode)
    
    if name not in TOOLS:
        return ToolResult(content=f"未知工具: {name}", is_error=True, error_kind="unknown_tool")

    if not is_tool_allowed(name, mode):
        return ToolResult(
            content=f"当前为规划模式，禁止执行工具 {name}；请继续分析并输出计划",
            is_error=True,
            error_kind="mode_denied",
        )

    return TOOLS[name]["execute"](arguments, cancel_token=cancel_token)


def execute_tool_call(
    call: ToolCall, 
    cancel_token: CancellationToken | None = None,
    *,
    mode: AgentMode = AgentMode.DEFAULT,
) -> ToolResult:
    '''
        ToolCall 中 arguments_json: str 转换为 execute_tool 使用的字典
        然后调用 execute_tool 执行工具，返回 ToolResult
    '''
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    mode = AgentMode(mode)

    try:
        # 名称不存在时先返回未知工具，避免被参数解析错误掩盖。
        if (
            call.name not in TOOLS
            or not is_tool_allowed(call.name, mode)
        ):
            return execute_tool(call.name, {}, cancel_token=cancel_token, mode=mode)
        arguments = json.loads(call.arguments_json)
    except json.JSONDecodeError as exc:
        return ToolResult(content="工具参数不是有效的 JSON", is_error=True)

    if isinstance(arguments, dict) is False:
        return ToolResult(content="工具参数必须是 JSON 对象", is_error=True)
    
    results = execute_tool(call.name, arguments, cancel_token=cancel_token, mode=mode)
    return results


def build_tools(protocol: Literal["openai", "anthropic"], mode: AgentMode = AgentMode.DEFAULT,) -> list[dict]:
    mode = AgentMode(mode)
    ret = []
    if protocol not in ("openai", "anthropic"):
        raise ValueError(f"不支持的工具协议：{protocol}")

    for name, tool in TOOLS.items():
        if not is_tool_allowed(name, mode):
            continue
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


def is_tool_concurrency_safe(name: str) -> bool:
    """查询工具是否明确声明允许并发；未知工具默认不允许。"""
    tool = TOOLS.get(name)
    if tool is None:
        return False

    return tool.get("is_concurrency_safe", False) is True


def is_tool_allowed(
    name: str,
    mode: AgentMode,
) -> bool:
    """查询当前模式是否允许执行该工具。"""
    mode = AgentMode(mode)

    if name not in TOOLS:
        return False

    if mode == AgentMode.DEFAULT:
        return True
    elif mode == AgentMode.PLAN:
        if name in PLAN_ALLOWED_TOOLS:
            return True
        return False