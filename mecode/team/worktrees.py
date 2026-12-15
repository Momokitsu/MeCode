"""仅管理 MeCode 命名的独立分支，使用 Git 自身的非强制保护。"""

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryFile

from mecode.security import clean_env, redact


def git(root: Path, *args, check=True):
    """禁用仓库的外部 diff、监视器和钩子，避免探测时执行项目脚本。"""
    env = clean_env()
    env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    command = [
        shutil.which("git", path=env["PATH"]) or "git",
        "--no-pager",
        "-c",
        "core.hooksPath=NUL",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "submodule.recurse=false",
        "-C",
        str(root),
        *args,
    ]
    with TemporaryFile() as f:
        result = subprocess.run(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        f.seek(0)
        text = f.read(1000000).decode("utf-8", "replace").strip()
        if f.read(1):
            raise ValueError("Git 输出过大，请缩小范围")
    if check and result.returncode:
        raise ValueError(redact(text) or "Git 命令失败")
    return redact(text)


class Worktrees:
    """独立任务只基于已提交的 HEAD，保留主目录的暂存区和未跟踪文件。"""

    def __init__(self, cfg):
        self.root = cfg.root
        self.base = cfg.data / "trees"

    def path(self, name):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,45}", name):
            raise ValueError("工作树名称无效")
        path = self.base / name
        if path.resolve() != path or self.base.resolve() != self.base:
            raise ValueError("工作树不能为链接")
        return path

    def create(self, name):
        path = self.path(name)
        if path.exists():
            raise ValueError("工作树已存在")
        self.base.mkdir(parents=True, exist_ok=True)
        git(self.root, "worktree", "add", "-b", f"mecode/{name}", str(path), "HEAD")
        return str(path)

    def checked(self, name):
        path = self.path(name)
        if not path.is_dir() or git(path, "branch", "--show-current") != f"mecode/{name}":
            raise ValueError("工作树不存在或已切换分支")
        if Path(git(path, "rev-parse", "--path-format=absolute", "--git-common-dir")) != Path(
            git(self.root, "rev-parse", "--path-format=absolute", "--git-common-dir")
        ):
            raise ValueError("工作树不属于当前仓库")
        return path

    def run(self, action="list", name=""):
        if action == "list":
            return git(self.root, "worktree", "list")
        if action == "create":
            return self.create(name)
        path = self.checked(name)
        if action == "diff":
            return (
                git(path, "status", "--short")
                + "\n"
                + git(
                    path,
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    git(self.root, "merge-base", "HEAD", f"mecode/{name}"),
                )
            )
        if git(path, "status", "--porcelain", "--ignored", "--untracked-files=all"):
            raise ValueError("工作树有未保存或忽略的文件，拒绝清理或集成")
        if action == "remove":
            git(self.root, "worktree", "remove", str(path))
            return "工作树已清理，保留分支"
        if action == "merge":
            if git(self.root, "status", "--porcelain", "--untracked-files=all"):
                raise ValueError("主工作区不干净，拒绝集成")
            return git(self.root, "merge", "--ff-only", "--no-overwrite-ignore", f"mecode/{name}")
        raise ValueError("不支持的工作树操作")
