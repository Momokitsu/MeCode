"""
写文件工具:
用 Path(path) 创建路径对象，检查绝对路径，不符合时抛出 ValueError。
把内容编码为 UTF-8, 缺少的父目录时创建，写入后并取得它返回的实际字节数。
返回写入字节数和路径。执行入口将文件操作异常转换成 ToolResult。

执行:
检查 path、`content` 都存在。
检查两者都是字符串，空字符串 content 允许通过。
调用 write_file(path, content)。
捕获 (OSError, ValueError)，返回 is_error=True 的 ToolResult；成功则把确认文字放进 ToolResult.content。
"""

from pathlib import Path

from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import ToolResult
from mecode.storage import atomic_write, snapshot


def write_file(
    path: str,
    content: str,
    *,
    cancel_token: CancellationToken | None = None,
) -> str:
    r"""
    path: 目标文件的绝对路径。
    content: 要写入的完整文本。已有文件会被覆盖，空字符串会清空文件。
    返回: 确认文字，例如 成功写入 6 字节到 E:\Dev\MeCode\note.txt。
    """
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    target: Path = Path(path)
    if not target.is_absolute():
        raise ValueError("文件路径必须为绝对路径")

    data = content.encode("utf-8")

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()

    target.parent.mkdir(parents=True, exist_ok=True)

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()

    atomic_write(target, data, expected=snapshot(target), token=cancel_token)
    bytes_written = len(data)

    return f"成功写入 {bytes_written} 字节到 {target}"


def validate_arguments(arguments: dict[str, object]) -> ToolResult | None:
    """检查参数。合法时返回 None，否则返回错误结果。"""
    for field in ("path", "content"):
        if field not in arguments:
            return ToolResult(content=f"缺少参数 {field}", is_error=True)
        if type(arguments[field]) is not str:
            return ToolResult(content=f"参数 {field} 需为字符串", is_error=True)
    return None


def _run_write_file(
    arguments: dict[str, object],
    cancel_token: CancellationToken | None = None,
) -> ToolResult:
    error = validate_arguments(arguments)
    if error is not None:
        return error

    try:
        ret = write_file(arguments["path"], arguments["content"], cancel_token=cancel_token)
    except (OSError, ValueError) as exc:
        return ToolResult(content=str(exc), is_error=True)

    return ToolResult(content=ret)


# 名称、描述、参数和执行入口在工具模块内一起维护。
TOOL = {
    "name": "write_file",
    "description": (
        "新建文件或将完整文本以 UTF-8 写入指定绝对路径，自动创建缺失的父目录。"
        "已有文件会被完整覆盖，空 content 会清空文件；本工具不是追加写入。"
        "适用于新建文件或明确需要的完整写入，局部修改已有文件优先使用 edit_file。"
        "返回实际写入的字节数和目标路径。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "目标文件的绝对路径。若父目录不存在，将自动创建所需的父目录。",
            },
            "content": {
                "type": "string",
                "description": "要写入文件的完整文本内容。若文件已存在，将覆盖原有内容。传入空字符串将创建空文件或清空已有文件。",
            },
        },
        "required": ["path", "content"],
    },
    "execute": _run_write_file,
    "validate": validate_arguments,
    "is_concurrency_safe": False,
}
