"""
读文件工具:
用 Path(path) 创建路径对象。路径必须是绝对路径，`offset >= 0`，`limit > 0`，不符合时抛出带具体说明的 ValueError。
用二进制方式读取前 512 字节。如果含 b"\x00"，抛出 ValueError("不支持读取二进制文件")。这是教材采用的简单检测方法。
用 UTF-8 打开文件，跳过前 offset 行，最多读取 limit 行。可以用 itertools.islice(file, offset, offset + limit)。
用 enumerate(..., start=offset + 1) 添加行号，再用换行符拼接。去掉每行末尾的换行时，用 rstrip("\r\n")，保留代码的缩进。
文件不存在、权限不足和解码失败时抛出异常，工具执行入口将其转换成 ToolResult。

执行：
检查必填参数 path, 缺少时返回错误结果。
取出 path、`offset`、`limit`。后两项用 arguments.get("offset", 0) 和 arguments.get("limit", 200) 提供默认值。
检查 path 是字符串，`offset`、`limit` 用 type(value) is int 检查。错误提示指出具体参数。
调用已有的读取函数，并转换结果
"""

from pathlib import Path

from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import ToolResult


def read_file(path: str, offset: int = 0, limit: int = 200, *, token=None) -> str:
    """
    path: 文件的绝对路径
    offset: 偏移量跳过多少行，默认 0, 从第一行开始。
    limit: 最多返回多少行，默认 200
    返回: 带原始行号的文本，例如 "1\t第一行\n2\t第二行"
    """
    target = Path(path)
    if not target.is_absolute():
        raise ValueError("文件路径必须为绝对路径")
    if offset < 0:
        raise ValueError("offset 必须大于等于 0")
    if limit <= 0:
        raise ValueError("limit 必须大于 0")

    if not target.exists():
        raise FileNotFoundError(f"Error: file not found: {target}")
    if not target.is_file():
        raise IsADirectoryError(f"Error: not a file: {target}")

    with open(target, "rb") as f:
        text = f.read(512)
        if b"\x00" in text:
            raise ValueError("不支持读取二进制文件")

    numbered = []
    with open(target, "r", encoding="utf-8") as f:
        size = 0
        for i in range(1, offset + limit + 1):
            if token:
                token.raise_if_cancelled()
            line = f.readline(1048577)
            if not line:
                break
            if len(line) > 1048576:
                raise ValueError("单行超过 1 MiB 字符")
            if i <= offset:
                continue
            size += len(line)
            if size > 2000000:
                numbered.append(f"读取上限，请从 offset={i - 1} 继续")
                break
            line = line.rstrip("\r\n")
            numbered.append(f"{i}\t{line}")

    return "\n".join(numbered)


def _run_read_file(
    arguments: dict[str, object],
    cancel_token: CancellationToken | None = None,
) -> ToolResult:
    if "path" not in arguments:
        return ToolResult(content="缺少参数 path", is_error=True)

    path = arguments["path"]
    offset = arguments.get("offset", 0)
    limit = arguments.get("limit", 200)

    if type(path) is not str:
        return ToolResult(content="参数 path 需为字符串", is_error=True)
    if type(offset) is not int:
        return ToolResult(content="参数 offset 需为整数", is_error=True)
    if type(limit) is not int:
        return ToolResult(content="参数 limit 需为整数", is_error=True)

    try:
        content = read_file(path, offset=offset, limit=limit, token=cancel_token)
    except (OSError, ValueError) as exc:
        return ToolResult(content=str(exc), is_error=True)

    return ToolResult(content=content)


# 名称、描述、参数和执行入口在工具模块内一起维护。
TOOL = {
    "name": "read_file",
    "description": (
        "读取已有 UTF-8 文本文件，返回带原始行号的内容。"
        "阅读文件优先使用本工具，而不是 bash 的 cat/head/tail。"
        "path 必须为绝对文件路径。默认跳过 0 行、最多读取 200 行，"
        "大文件使用 offset 和 limit 读取所需范围。"
        "编辑已有文件前先读取相关原文。"
        "返回的行号用于定位，不属于文件原文。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "要读取的已有 UTF-8 文本文件的绝对路径。",
            },
            "offset": {
                "type": "integer",
                "description": "从文件开头跳过的行数。0 从第 1 行开始，10 从第 11 行开始。",
                "minimum": 0,
                "default": 0,
            },
            "limit": {
                "type": "integer",
                "description": "最多返回的行数，必须大于 0，默认 200。",
                "minimum": 1,
                "default": 200,
            },
        },
        "required": ["path"],
    },
    "execute": _run_read_file,
    "is_concurrency_safe": True,
}
