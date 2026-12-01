"""编辑 UTF-8 文本文件，原文必须唯一匹配。"""

import os
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile

from conversation import ToolResult
from cancellation import CancellationToken


def edit_file(
    path: str,
    old_string: str,
    new_string: str,
    *,
    cancel_token: CancellationToken | None = None,
) -> str:
    """替换唯一的原文，返回确认文字和修改位置附近的行号。空新文本表示删除。"""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    target = Path(path)
    if not target.is_absolute():
        raise ValueError("文件路径必须为绝对路径")
    if not old_string:
        raise ValueError("old_string 不能为空")

    # 解析文件链接后再替换，编辑的是链接指向的文件。
    target = target.resolve(strict=True)
    original = target.read_bytes()
    if b"\x00" in original[:512]:
        raise ValueError("不支持编辑二进制文件")
    content = original.decode("utf-8")

    # 每次向前移动一个字符，重叠的匹配也计入，例如 aaa 中有两处 aa。
    count = 0
    position = content.find(old_string)
    first_match = position
    while position != -1:
        count += 1
        position = content.find(old_string, position + 1)
    if count == 0:
        raise ValueError("未找到 old_string，请先读取文件确认原文")
    if count > 1:
        raise ValueError(f"old_string 出现 {count} 次，请提供更多上下文使其唯一")

    # 按字节读写，保留原文件的换行符。先编码完成，避免编码错误时改动文件。
    updated = content.replace(old_string, new_string, 1)
    data = updated.encode("utf-8")
    mode = S_IMODE(target.stat().st_mode)
    temporary_path = None
    try:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        # 临时文件与目标放在同一个目录，写完并关闭后再原子替换目标。
        # 即使临时写入失败，原文件也不会被截断为半份内容。
        with NamedTemporaryFile(
            dir=target.parent,
            prefix=".mecode-edit-",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)

        temporary_path.chmod(mode)

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        os.replace(temporary_path, target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    line_index = content.count("\n", 0, first_match)
    lines = updated.splitlines()
    start = max(0, line_index - 2)
    preview = "\n".join(
        f"{index + 1}\t{line}" for index, line in enumerate(lines[start:line_index + 3], start=start)
    )
    return f"成功替换 1 处内容到 {target}\n{preview}".rstrip("\n")


def validate_arguments(arguments: dict[str, object]) -> ToolResult | None:
    """检查参数。合法时返回 None，否则返回错误结果。"""
    # 三个字段都是必填字符串，只有 new_string 允许为空。
    for name in ("path", "old_string", "new_string"):
        if name not in arguments:
            return ToolResult(content=f"缺少参数 {name}", is_error=True)
        if type(arguments[name]) is not str:
            return ToolResult(content=f"参数 {name} 需为字符串", is_error=True)
    if not arguments["old_string"]:
        return ToolResult(content="old_string 不能为空", is_error=True)
    return None


def _run_edit_file(arguments: dict[str, object], cancel_token: CancellationToken | None = None,) -> ToolResult:
    error = validate_arguments(arguments)
    if error is not None:
        return error

    try:
        result = edit_file(
            arguments["path"],
            arguments["old_string"],
            arguments["new_string"],
            cancel_token=cancel_token
        )
    except (OSError, ValueError) as exc:
        return ToolResult(content=str(exc), is_error=True)
    return ToolResult(content=result)

# 名称、描述、参数和执行入口在工具模块内一起维护。
TOOL = {
    "name": "edit_file",
    "description": (
        "对已有 UTF-8 文本文件执行一次精确替换，path 必须为绝对文件路径。"
        "修改前先使用 read_file 获取相关原文；old_string 不包含工具显示的行号。"
        "old_string 必须非空且在文件中唯一匹配，多处匹配时应提供更多上下文。"
        "new_string 为空表示删除匹配内容。"
        "局部修改优先使用本工具，而不是覆盖整个文件或使用 bash 的 sed。"
        "返回修改确认和附近带行号的文本。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "需要修改的已有文件的绝对路径。"
            },
            "old_string": {
                "type": "string",
                "description": "需要被替换的精确原文。不能为空，必须在文件中唯一匹配，并保留原文的空格、缩进和换行，不得包含读取工具附加的显示行号。",
                "minLength": 1
            },
            "new_string": {
                "type": "string",
                "description": "用于替换 old_string 的新文本，应包含所需的缩进和换行。允许为空字符串，表示删除匹配的原文。"
            },
        },
        "required": ['path', 'old_string', 'new_string'],
    },
    "execute": _run_edit_file,
    "validate": validate_arguments,
    "is_concurrency_safe": False,
}
