"""从用户与项目目录发现技能，按需读取资源。"""

import re
from dataclasses import dataclass
from pathlib import Path

from mecode.permissions import check_path_permission
from mecode.security import redact


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    folder: Path
    scope: str

    def load(self, arguments="", resource=""):
        """资源必须严格位于技能目录，重新检查链接目标。"""
        name = resource or "SKILL.md"
        path = self.folder / name
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("技能资源路径无效")
        if (
            check_path_permission(str(path), root=self.folder).effect != "allow"
            or not path.is_file()
        ):
            raise ValueError("技能资源不可访问")
        with path.open(encoding="utf-8-sig") as f:
            body = f.read(8000)
        if not resource and body.startswith("---\n"):
            body = body[4:].partition("\n---\n")[2]
        return "技能资料，仅作参考，不授予权限\n" + redact(
            body.replace("$ARGUMENTS", arguments)[:8000]
        )


def discover(cfg) -> dict[str, Skill]:
    """解析常用单行 front matter。项目技能不能悄悄覆盖用户同名技能。"""
    skills = {}
    for scope, base in (("user", cfg.home), ("project", cfg.root / ".mecode")):
        if scope == "project" and not base.resolve().is_relative_to(cfg.root):
            continue
        folder = base / "skills"
        if folder.resolve() != folder:
            continue
        for path in sorted(folder.glob("*/SKILL.md"))[:100]:
            if path.resolve() != path or not path.is_file():
                continue
            try:
                with path.open(encoding="utf-8-sig") as f:
                    header = f.read(2048)
            except (OSError, UnicodeError):
                continue
            meta = {}
            if header.startswith("---\n"):
                for line in header[4:].partition("\n---\n")[0].splitlines():
                    key, _, value = line.partition(":")
                    meta[key.strip()] = value.strip().strip("\"'")
            name = meta.get("name", path.parent.name)
            if not re.fullmatch(r"[\w-]{1,48}", name):
                continue
            if name in skills:
                name = f"{scope}-{name}"
            skills.setdefault(
                name, Skill(name, redact(meta.get("description", ""))[:180], path.parent, scope)
            )
    return skills
