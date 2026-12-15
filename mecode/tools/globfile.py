"""按文件名模式查找文件，支持 ** 递归匹配。"""

from pathlib import Path

from mecode.config import PERMISSION_ROOT, PROJECT_ROOT
from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import ToolResult
from mecode.permissions import PermissionPathError, check_path_permission

from .file_search import checked_glob_files


def glob_files(pattern: str, path: str | None = None, *, root=None, token=None) -> str:
    """搜索指定根目录，返回修改时间倒序的相对路径，最多 200 项。"""
    if not pattern:
        raise ValueError("pattern 不能为空")
    pattern_path = Path(pattern)
    if pattern_path.anchor or ".." in pattern_path.parts:
        raise ValueError("pattern 必须是搜索根目录下的相对模式，请用 path 指定根目录")

    base = (root or PROJECT_ROOT) if path is None else Path(path)
    if not base.is_absolute():
        raise ValueError("搜索路径必须为绝对路径")
    candidates, skipped = checked_glob_files(
        base, pattern, root=root or PERMISSION_ROOT, token=token
    )

    matches = []
    for candidate in candidates:
        if token:
            token.raise_if_cancelled()
        relative = candidate.relative_to(base)
        if check_path_permission(str(candidate), root=root or PERMISSION_ROOT).effect != "allow":
            skipped += 1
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
    paths = [relative for _, relative in matches[:200]]
    if not paths:
        paths.append("未找到匹配文件")
    if len(matches) > 200:
        paths.append(f"其余 {len(matches) - 200} 个匹配文件已省略")
    if skipped:
        paths.append(f"因路径限制或无法访问跳过 {skipped} 项")
    return "\n".join(paths)


def _run_glob(
    arguments: dict[str, object], cancel_token: CancellationToken | None = None, root=None
) -> ToolResult:
    if "pattern" not in arguments:
        return ToolResult(content="缺少参数 pattern", is_error=True)
    pattern = arguments["pattern"]
    if type(pattern) is not str:
        return ToolResult(content="参数 pattern 需为字符串", is_error=True)
    if "path" in arguments and type(arguments["path"]) is not str:
        return ToolResult(content="参数 path 需为字符串", is_error=True)

    try:
        result = glob_files(pattern, arguments.get("path"), root=root, token=cancel_token)
    except PermissionPathError as exc:
        return ToolResult(content=str(exc), is_error=True, error_kind="permission_denied")
    except (OSError, ValueError) as exc:
        return ToolResult(content=str(exc), is_error=True)
    return ToolResult(content=result)


# 名称、描述、参数和执行入口在工具模块内一起维护。
TOOL = {
    "name": "glob",
    "description": (
        "按文件名模式查找文件，查找文件路径时优先使用本工具。"
        "pattern 是相对于搜索根目录的模式，例如 **/*.py，不能包含绝对路径或 ..。"
        "path 为可选的绝对目录路径，省略时搜索项目根目录。"
        "排除 SKIP_DIRS 中的目录，按修改时间倒序返回最多 200 个文件路径。"
        "结果路径相对于搜索根目录；传给 read_file 等工具前应转换为绝对路径。"
        "搜索文件内容应使用 grep。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "用于匹配文件路径的相对 Glob 模式，支持通配符 *、? 和递归匹配 **。例如 **/*.py。禁止使用绝对路径或包含 .. 路径组件的模式。",
                "minLength": 1,
            },
            "path": {
                "type": "string",
                "description": "执行文件搜索的根目录绝对路径。省略时使用当前项目根目录。",
            },
        },
        "required": ["pattern"],
    },
    "execute": _run_glob,
    "is_concurrency_safe": True,
}
