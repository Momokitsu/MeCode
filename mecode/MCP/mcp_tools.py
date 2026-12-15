"""把已发现的远端工具包装成 MeCode 工具，保留真实的服务器和工具名称。"""

import hashlib
import json
import re
from copy import deepcopy

from jsonschema import Draft202012Validator, SchemaError

from mecode.core.conversation import ToolResult

from .mcp_runtime import MCPRuntime, json_copy


def model_name(server_id: str, remote_name: str) -> str:
    # 摘要取自完整的二元组，即使清洗或截断后相同也能区分。
    identity = json.dumps([server_id, remote_name], ensure_ascii=True).encode()
    digest = hashlib.sha256(identity).hexdigest()[:16]
    prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp_{server_id}_{remote_name}")
    return f"{prefix[:47]}_{digest}"


def _check_schema(schema: dict) -> None:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("根 schema 必须是 object")

    def check(value):
        if isinstance(value, dict):
            # 输入由本地校验，输出由 SDK 校验，两边都不能隐式读取外部文档。
            if any(key in value for key in ("$ref", "$dynamicRef", "$recursiveRef")):
                raise ValueError("暂不支持引用其他 schema")
            if "$schema" in value and value["$schema"] != Draft202012Validator.META_SCHEMA["$id"]:
                raise ValueError("仅支持 JSON Schema 2020-12")
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)

    check(schema)
    Draft202012Validator.check_schema(schema)


def _wrap(runtime: MCPRuntime, server_id: str, definition: dict) -> dict:
    if len(json.dumps(definition, ensure_ascii=False)) > 64000:
        raise ValueError("单个工具定义过大")
    remote = definition["name"]
    schema = deepcopy(definition["inputSchema"])
    _check_schema(schema)
    if "outputSchema" in definition:
        _check_schema(definition["outputSchema"])
    if definition.get("execution", {}).get("taskSupport") == "required":
        raise ValueError("需要异步任务协议")
    validator = Draft202012Validator(schema)

    def validate(arguments):
        try:
            error = next(validator.iter_errors(json_copy(arguments)), None)
        except (TypeError, ValueError, RecursionError, OverflowError):
            return ToolResult("MCP 工具参数不是有效的 JSON", True, "invalid_arguments")
        if error is not None:
            return ToolResult(f"MCP 参数不符合工具定义：{error.message}", True, "invalid_arguments")
        return None

    def execute(arguments, *, cancel_token=None):
        return runtime.call_tool(remote, arguments, cancel_token=cancel_token)

    return {
        "name": model_name(server_id, remote),
        "description": f"外部工具 {server_id}/{remote}。{definition.get('description') or ''}",
        "input_schema": schema,
        "server_id": server_id,
        "remote_name": remote,
        "validate": validate,
        "execute": execute,
        "is_available": lambda: runtime.is_available,
    }


def adapt_tools(runtime: MCPRuntime, definitions: list[dict]) -> tuple[list[dict], list[str]]:
    """一次准备全部可用工具。单项不兼容时保留其他工具，并给 UI 返回原因。"""
    tools, skipped = [], []
    for definition in definitions:
        try:
            tools.append(_wrap(runtime, runtime.server_id, definition))
        except (SchemaError, ValueError, RecursionError, OverflowError, re.error):
            skipped.append(f"{definition['name']!r} 的 schema 或执行方式暂不支持")
    return tools, skipped
