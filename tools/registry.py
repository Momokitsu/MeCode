"""按工具名称分发执行，并组装协议所需的工具描述和消息。"""

import json
from collections.abc import Callable
from copy import deepcopy
from typing import Literal

from cancellation import CancellationToken
from conversation import ToolResult, ToolCall, AgentMode
from permissions import (
    ApprovalCallback,
    check_path_permission,
    decide_bash_permission,
    default_permission,
)
from config import (
    PLAN_ALLOWED_TOOLS, PERMISSION_ROOT, PROJECT_ROOT,
    BASH_PERMISSION_RULES
)
from . import TOOLS


def execute_tool(
    name: str,
    arguments: dict[str, object],
    cancel_token: CancellationToken | None = None,
    *,
    mode: AgentMode = AgentMode.DEFAULT,
    request_approval: ApprovalCallback | None = None,
    on_execute: Callable[[], None] | None = None,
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

    # 参数规则归工具模块所有；写入工具在审批之前先校验。
    validator = TOOLS[name].get("validate")
    if validator is not None:
        error = validator(arguments)
        if error is not None:
            return error

    error = _check_tool_path(name, arguments)
    if error is not None:
        return error

    # 先产生决策，再统一处理；路径检查通过不等于允许写入。
    error = _check_tool_permission(name, arguments, cancel_token, request_approval)
    if error is not None:
        return error

    # 审批可能等待较久，执行写入前再次确认路径边界。
    if name in {"write_file", "edit_file"}:
        error = _check_tool_path(name, arguments, before_execution=True)
        if error is not None:
            return error

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    if on_execute is not None:
        on_execute()
    return TOOLS[name]["execute"](arguments, cancel_token=cancel_token)


def _check_tool_path(
    name: str,
    arguments: dict[str, object],
    *,
    before_execution: bool = False,
) -> ToolResult | None:
    """统一路径目标和错误结果；None 表示这一阶段不阻止调用。"""
    if name not in {"read_file", "write_file", "edit_file", "glob", "grep"}:
        return None

    path = arguments.get("path")
    if name in {"glob", "grep"} and path is None and ("path" not in arguments or name == "grep"):
        path = str(PROJECT_ROOT)
    # 无效读取/搜索参数由原工具包装函数报告，不改变其参数约定。
    if type(path) is not str:
        return None

    decision = check_path_permission(
        path, root=PERMISSION_ROOT, allow_missing=(name == "write_file"),
    )
    if decision.effect != "allow":
        prefix = "执行前路径复查失败：" if before_execution else "权限拒绝："
        return ToolResult(
            content=f"{prefix}{decision.reason}",
            is_error=True,
            error_kind="permission_denied",
        )
    return None


def _check_tool_permission(
    name: str,
    arguments: dict[str, object],
    cancel_token: CancellationToken | None,
    request_approval: ApprovalCallback | None,
) -> ToolResult | None:
    """执行权限决策及单次审批；拒绝返回结果，取消继续向上传播。"""
    if name == "bash":
        command = arguments.get("command")
        if type(command) is not str:
            return ToolResult(
                content="参数 command 必须是字符串",
                is_error=True,
            )

        try:
            decision = decide_bash_permission(
                command,
                BASH_PERMISSION_RULES,
            )
        except (TypeError, ValueError) as exc:
            # 直接调用执行入口时，也不能使用无效的规则配置。
            return ToolResult(
                content=f"Bash 权限规则配置错误，本次未执行：{exc}",
                is_error=True,
                error_kind="permission_denied",
            )
    else:
        decision = default_permission(name)

    if decision.effect == "deny":
        return ToolResult(
            content=f"权限拒绝：{decision.reason}",
            is_error=True,
            error_kind="permission_denied",
        )

    if decision.effect == "ask":
        if request_approval is None:
            return ToolResult(
                content="此操作需要用户审批，但未提供审批入口，本次未执行",
                is_error=True,
                error_kind="permission_denied",
            )

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        approved = request_approval(
            name,
            deepcopy(arguments),
            decision.reason,
        )

        # 等待审批期间可能发生取消；即使返回允许，也必须先检查。
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        if approved is not True:
            return ToolResult(
                content=f"用户未批准本次 {name} 操作，工具未执行",
                is_error=True,
                error_kind="permission_denied",
            )

    return None


def execute_tool_call(
    call: ToolCall,
    cancel_token: CancellationToken | None = None,
    *,
    mode: AgentMode = AgentMode.DEFAULT,
    request_approval: ApprovalCallback | None = None,
    on_execute: Callable[[], None] | None = None,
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

    return execute_tool(
        call.name,
        arguments,
        cancel_token=cancel_token,
        mode=mode,
        request_approval=request_approval,
        on_execute=on_execute,
    )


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
