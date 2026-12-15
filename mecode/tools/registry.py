"""按工具名称分发执行，并组装协议所需的工具描述和消息。"""

import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from threading import current_thread, main_thread
from typing import Literal

from jsonschema import Draft202012Validator

from mecode.config import BASH_PERMISSION_RULES, PERMISSION_ROOT, PLAN_ALLOWED_TOOLS, PROJECT_ROOT
from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.core.conversation import AgentMode, ToolCall, ToolResult
from mecode.permissions import (
    ApprovalCallback,
    check_path_permission,
    decide_bash_permission,
    default_permission,
)
from mecode.security import redact
from mecode.storage import snapshot

from . import TOOLS


class ToolRegistry:
    """每次启动独立保存工具，断线后保留原名映射以识别过期调用。"""

    def __init__(self, root=None, *, rules=None, allowed=None):
        self.root = root
        self.rules = rules
        self.allowed_bash_commands = set()
        self.visible_mcp = None
        self.worker_approval = None
        self.changes = self.results = self.hook = None
        self.tools = {k: v for k, v in TOOLS.items() if allowed is None or k in allowed}

    def bind_results(self, store) -> None:
        """让长输出的写入与分页读取始终指向同一会话。"""
        if "read_result" not in self.tools:
            self.add(
                "read_result",
                "分页读取本会话长结果，offset 按字符计",
                {"id": {"type": "string"}, "offset": {"type": "integer", "minimum": 0}},
                ["id"],
                self._read_result,
            )
        self.results = store

    def _read_result(self, args, **kwargs) -> ToolResult:
        return ToolResult(self.results.expand(args["id"], args.get("offset", 0)))

    def add(self, name, description, properties, required, handler, *, ask=False):
        """只供宿主注册本地工具，外部服务固定走 register_mcp。"""
        if name in self.tools:
            raise ValueError("工具重名")
        schema = dict(
            type="object", properties=properties, required=required, additionalProperties=False
        )
        self.tools[name] = dict(
            name=name,
            description=description,
            input_schema=schema,
            execute=handler,
            source="local",
            ask=ask,
        )

    def unregister(self, server_id):
        for name, tool in list(self.tools.items()):
            if tool.get("source") == "mcp" and tool["server_id"] == server_id:
                del self.tools[name]

    def register_mcp(self, definitions: list[dict]) -> None:
        pending = {}
        for tool in definitions:
            name = tool["name"]
            if name in self.tools or name in pending:
                raise ValueError(f"工具名称冲突：{name!r}")
            pending[name] = {**tool, "source": "mcp", "is_concurrency_safe": False}
        self.tools.update(pending)

    def approval_details(self, name: str) -> dict:
        tool = self.tools.get(name)
        if tool and tool.get("source") == "mcp":
            return {"server_id": tool["server_id"], "remote_name": tool["remote_name"]}
        return {}


def _tools(registry: ToolRegistry | None) -> dict:
    return registry.tools if registry is not None else TOOLS


def _available(tool: dict) -> bool:
    return tool.get("source") != "mcp" or tool["is_available"]()


def execute_tool(
    name,
    arguments,
    cancel_token=None,
    *,
    mode=AgentMode.DEFAULT,
    request_approval=None,
    on_execute=None,
    registry=None,
) -> ToolResult:
    """统一错误与输出管理，取消和中断必须继续交给 Agent 处理。"""
    try:
        result = _execute(
            name,
            arguments,
            cancel_token,
            mode=mode,
            request_approval=request_approval,
            on_execute=on_execute,
            registry=registry,
        )
    except AgentCancelled:
        raise
    except (ValueError, OSError) as exc:
        result = ToolResult(redact(str(exc)), True)
    except Exception as exc:
        result = ToolResult(f"工具异常 {type(exc).__name__}，执行状态可能未知", True)
    if registry and registry.results:
        result = registry.results.limit(result)
    return result


def _execute(
    name: str,
    arguments: dict[str, object],
    cancel_token: CancellationToken | None = None,
    *,
    mode: AgentMode = AgentMode.DEFAULT,
    request_approval: ApprovalCallback | None = None,
    on_execute: Callable[[], None] | None = None,
    registry: ToolRegistry | None = None,
) -> ToolResult:
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    mode = AgentMode(mode)

    tool = _tools(registry).get(name)
    if tool is None:
        return ToolResult(content=f"未知工具: {name}", is_error=True, error_kind="unknown_tool")
    if not is_tool_allowed(name, mode, registry=registry):
        if mode == AgentMode.DEFAULT:
            return ToolResult("请先通过 find_mcp 加载工具", True, "tool_unavailable")
        return ToolResult(
            content=f"当前为规划模式，禁止执行工具 {name}；请继续分析并输出计划",
            is_error=True,
            error_kind="mode_denied",
        )

    # 参数规则归工具模块所有；写入工具在审批之前先校验。
    if not _available(tool):
        return ToolResult("MCP 服务已不可用，工具未执行", True, "tool_unavailable")
    validator = tool.get("validate")
    if validator is not None:
        error = validator(arguments)
        if error is not None:
            return error

    if tool.get("source") != "mcp" and not Draft202012Validator(tool["input_schema"]).is_valid(
        arguments
    ):
        return ToolResult("参数不符合工具定义", True, "invalid_arguments")
    root = registry.root if registry else None
    error = _check_tool_path(name, arguments, root=root)
    if error is not None:
        return error

    # 先产生决策，再统一处理；路径检查通过不等于允许写入。
    changes = registry.changes if registry else None
    prepared = None
    if changes and name in {"write_file", "edit_file"}:
        prepared = changes.prepare(name, arguments)
    error = _check_tool_permission(
        name,
        arguments,
        cancel_token,
        request_approval,
        registry=registry,
        tool=tool,
        preview=prepared[-1] if prepared else "",
    )
    if error is not None:
        return error

    # 审批可能等待较久，执行写入前再次确认路径边界。
    if name in {"write_file", "edit_file"}:
        error = _check_tool_path(name, arguments, before_execution=True, root=root)
        if error is not None:
            return error

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    if not _available(tool):
        return ToolResult("审批期间 MCP 服务已断开，工具未执行", True, "tool_unavailable")
    if on_execute is not None:
        on_execute()
    if prepared:
        return changes.apply(prepared, arguments, cancel_token)
    extra = {"root": root} if root and name in {"grep", "glob", "bash"} else {}
    if changes and name == "read_file":
        path = Path(arguments["path"]).resolve(strict=True)
        track = path.stat().st_size <= 8388608
        if track:
            before = snapshot(path)
    result = tool["execute"](arguments, cancel_token=cancel_token, **extra)
    if changes and name == "read_file" and track and not result.is_error:
        changes.observe(path, before)
    return result


def _check_tool_path(
    name: str,
    arguments: dict[str, object],
    *,
    before_execution: bool = False,
    root=None,
) -> ToolResult | None:
    """统一路径目标和错误结果；None 表示这一阶段不阻止调用。"""
    if name not in {"read_file", "write_file", "edit_file", "glob", "grep"}:
        return None

    path = arguments.get("path")
    if name in {"glob", "grep"} and path is None and ("path" not in arguments or name == "grep"):
        path = str(root or PROJECT_ROOT)
    # 无效读取/搜索参数由原工具包装函数报告，不改变其参数约定。
    if type(path) is not str:
        return None

    decision = check_path_permission(
        path,
        root=root or PERMISSION_ROOT,
        allow_missing=(name == "write_file"),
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
    *,
    registry,
    tool,
    preview,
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
                registry.rules
                if registry and registry.rules is not None
                else BASH_PERMISSION_RULES,
            )
        except (TypeError, ValueError) as exc:
            # 直接调用执行入口时，也不能使用无效的规则配置。
            return ToolResult(
                content=f"Bash 权限规则配置错误，本次未执行：{exc}",
                is_error=True,
                error_kind="permission_denied",
            )
    else:
        if tool.get("source") == "local":
            if not tool["ask"]:
                return None
            decision = default_permission(name)
        else:
            decision = default_permission(name, is_mcp=tool.get("source") == "mcp")

    if decision.effect == "deny":
        return ToolResult(
            content=f"权限拒绝：{decision.reason}",
            is_error=True,
            error_kind="permission_denied",
        )

    if decision.effect == "ask":
        if registry and name == "bash" and command in registry.allowed_bash_commands:
            return None
        if request_approval is None or (
            current_thread() is not main_thread()
            and (not registry or request_approval is not registry.worker_approval)
        ):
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
            decision.reason + ("\n" + preview if preview else ""),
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
    registry: ToolRegistry | None = None,
) -> ToolResult:
    """
    ToolCall 中 arguments_json: str 转换为 execute_tool 使用的字典
    然后调用 execute_tool 执行工具，返回 ToolResult
    """
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    mode = AgentMode(mode)

    try:
        # 名称不存在时先返回未知工具，避免被参数解析错误掩盖。
        if (
            call.name not in _tools(registry)
            or not is_tool_allowed(call.name, mode, registry=registry)
            or not _available(_tools(registry)[call.name])
        ):
            return execute_tool(
                call.name, {}, cancel_token=cancel_token, mode=mode, registry=registry
            )
        arguments = json.loads(call.arguments_json)
    except (ValueError, RecursionError):
        return ToolResult("工具参数不是有效的 JSON", True, "invalid_arguments")

    if isinstance(arguments, dict) is False:
        return ToolResult("工具参数必须是 JSON 对象", True, "invalid_arguments")

    return execute_tool(
        call.name,
        arguments,
        cancel_token=cancel_token,
        mode=mode,
        request_approval=request_approval,
        on_execute=on_execute,
        registry=registry,
    )


def build_tools(
    protocol: Literal["openai", "anthropic"],
    mode: AgentMode = AgentMode.DEFAULT,
    *,
    registry: ToolRegistry | None = None,
) -> list[dict]:
    mode = AgentMode(mode)
    ret = []
    if protocol not in ("openai", "anthropic"):
        raise ValueError(f"不支持的工具协议：{protocol}")

    for name, tool in _tools(registry).items():
        if not is_tool_allowed(name, mode, registry=registry) or not _available(tool):
            continue
        definition = {
            "name": name,
            "description": tool["description"],
        }

        schema = deepcopy(tool["input_schema"])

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


def is_tool_concurrency_safe(name: str, *, registry: ToolRegistry | None = None) -> bool:
    """查询工具是否明确声明允许并发；未知工具默认不允许。"""
    tool = _tools(registry).get(name)
    if tool is None:
        return False

    return tool.get("is_concurrency_safe", False) is True


def is_tool_allowed(
    name: str,
    mode: AgentMode,
    *,
    registry: ToolRegistry | None = None,
) -> bool:
    """查询当前模式是否允许执行该工具。"""
    mode = AgentMode(mode)

    if name not in _tools(registry):
        return False

    if mode == AgentMode.DEFAULT:
        if (
            registry
            and registry.visible_mcp is not None
            and registry.tools[name].get("source") == "mcp"
        ):
            return name in registry.visible_mcp
        return True
    elif mode == AgentMode.PLAN:
        if name in PLAN_ALLOWED_TOOLS:
            return True
        return False
