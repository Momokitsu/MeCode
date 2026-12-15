"""glob 和 grep 共用的受限文件遍历。"""

import fnmatch
import stat
from pathlib import Path

from mecode.config import SKIP_DIRS
from mecode.permissions import PermissionPathError, check_path_permission


def checked_glob_files(
    base: Path,
    pattern: str,
    *,
    root: Path,
    token=None,
) -> tuple[list[Path], int]:
    if not pattern:
        raise ValueError("pattern 不能为空")
    pattern_path = Path(pattern)
    if len(pattern_path.parts) > 128:
        raise ValueError("搜索模式过深")
    if not pattern_path.parts or pattern_path.anchor or ".." in pattern_path.parts:
        raise ValueError("pattern 必须是搜索根目录下的相对模式")
    if any("**" in part and part != "**" for part in pattern_path.parts):
        raise ValueError("** 必须单独作为路径组件")

    decision = check_path_permission(
        str(base),
        root=root,
    )
    if decision.effect != "allow":
        raise PermissionPathError(f"搜索根目录不允许访问：{decision.reason}")
    if not base.is_dir():
        raise NotADirectoryError(f"搜索路径不是目录：{base}")

    parts = pattern_path.parts
    # 尾随分隔符与末尾 ** 只匹配目录，搜索工具只返回文件。
    directories_only = pattern.endswith(("/", "\\")) or parts[-1] == "**"
    files: dict[Path, None] = {}
    skipped: set[Path] = set()

    visited = set()

    def inspect(path: Path) -> tuple[Path, int] | None:
        decision = check_path_permission(str(path), root=root)
        if decision.effect != "allow":
            skipped.add(path)
            return None
        try:
            return path.resolve(strict=True), path.stat().st_mode
        except (OSError, RuntimeError):
            skipped.add(path)
            return None

    def visit(directory: Path, index: int, ancestors: frozenset[Path]) -> None:
        if (directory, index) in visited:
            return
        visited.add((directory, index))
        info = inspect(directory)
        if info is None:
            return
        resolved, mode = info
        if not stat.S_ISDIR(mode):
            return
        if resolved in ancestors:
            skipped.add(directory)
            return
        branch = ancestors | {resolved}
        if index == len(parts):
            return
        part = parts[index]
        if part == "**":
            # 匹配零级目录时不重复将当前目录计入循环检查。
            visit(directory, index + 1, ancestors)
        try:
            entries = list(directory.iterdir())
        except OSError:
            skipped.add(directory)
            return
        for entry in entries:
            if token:
                token.raise_if_cancelled()
            if len(files) >= 50000:
                raise ValueError("候选文件超过 50000，请缩小搜索范围")
            if part != "**" and not fnmatch.fnmatch(entry.name, part):
                continue
            # 排除目录在进入之前处理；根目录自身名称不参与判断。
            if entry.name in SKIP_DIRS and (part == "**" or index + 1 < len(parts)):
                continue
            info = inspect(entry)
            if info is None:
                continue
            _, entry_mode = info
            if stat.S_ISDIR(entry_mode):
                if entry.name in SKIP_DIRS:
                    continue
                if part == "**":
                    visit(entry, index, branch)
                elif index + 1 < len(parts):
                    visit(entry, index + 1, branch)
            elif (
                part != "**"
                and index + 1 == len(parts)
                and not directories_only
                and stat.S_ISREG(entry_mode)
            ):
                files[entry] = None

    visit(base, 0, frozenset())
    return list(files), len(skipped)
