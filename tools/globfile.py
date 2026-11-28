"""按文件名模式查找文件，支持 ** 递归匹配。"""

from pathlib import Path

from conversation import ToolResult
from cancellation import CancellationToken
from config import PROJECT_ROOT, SKIP_DIRS


def glob_files(pattern: str, path: str | None = None) -> str:
    """搜索指定根目录，返回修改时间倒序的相对路径，最多 200 项。"""
    if not pattern:
        raise ValueError("pattern 不能为空")
    pattern_path = Path(pattern)
    if pattern_path.anchor or ".." in pattern_path.parts:
        raise ValueError("pattern 必须是搜索根目录下的相对模式，请用 path 指定根目录")

    base = PROJECT_ROOT if path is None else Path(path)
    if not base.is_absolute():
        raise ValueError("搜索路径必须为绝对路径")
    if not base.exists():
        raise FileNotFoundError(f"搜索目录不存在：{base}")
    if not base.is_dir():
        raise NotADirectoryError(f"搜索路径不是目录：{base}")

    matches = []
    for candidate in base.glob(pattern):
        relative = candidate.relative_to(base)
        # 按相对于根目录的部分判断，根目录自身的父目录名不影响搜索。
        if any(part in SKIP_DIRS for part in relative.parts[:-1]):
            continue
        if not candidate.is_file():
            continue
        try:
            modified = candidate.stat().st_mtime_ns
        except FileNotFoundError:
            # 搜索过程中被移走或删除的文件可以跳过。
            continue
        matches.append((modified, relative.as_posix()))

    # 先按路径打破同一修改时间的平局，使结果顺序稳定，再优先显示最近修改的文件。
    matches.sort(key=lambda item: item[1])
    matches.sort(key=lambda item: item[0], reverse=True)
    if not matches:
        return "未找到匹配文件"

    paths = [relative for _, relative in matches[:200]]
    if len(matches) > 200:
        paths.append(f"其余 {len(matches) - 200} 个匹配文件已省略")
    return "\n".join(paths)


def _run_glob(arguments: dict[str, object], cancel_token: CancellationToken | None = None,) -> ToolResult:
    if "pattern" not in arguments:
        return ToolResult(content="缺少参数 pattern", is_error=True)
    pattern = arguments["pattern"]
    if type(pattern) is not str:
        return ToolResult(content="参数 pattern 需为字符串", is_error=True)
    if "path" in arguments and type(arguments["path"]) is not str:
        return ToolResult(content="参数 path 需为字符串", is_error=True)

    try:
        result = glob_files(pattern, arguments.get("path"))
    except (OSError, ValueError) as exc:
        return ToolResult(content=str(exc), is_error=True)
    return ToolResult(content=result)

# 名称、描述、参数和执行入口在工具模块内一起维护。
TOOL = {
    "name": "glob",
    "description": "按文件名模式查找文件，例如 **/*.py 递归查找 Python 文件。path 是可选的绝对目录，默认项目根目录。忽略常见依赖和缓存目录，返回按修改时间倒序排列的相对路径，最多 200 个。",
    "input_schema": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "minLength": 1,
            },
            "path": {
                "type": "string",
            },
        },
        "required": ['pattern'],
    },
    "execute": _run_glob,
    "is_concurrency_safe": True,
}
