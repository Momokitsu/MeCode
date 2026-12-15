"""用户显式维护的长期记忆和项目指令。"""

import re

from mecode.permissions import check_path_permission
from mecode.security import redact
from mecode.storage import load_json, save_json


class Memory:
    """由用户明确选择长期保存的条目，项目记忆存放在工作区外。"""

    def __init__(self, cfg):
        self.paths = {"user": cfg.home / "memory.json", "project": cfg.data / "memory.json"}

    def run(self, command: str, prompts: list[str]):
        parts = command.split(maxsplit=2)
        if not parts:
            return (
                "\n".join(
                    f"{s} {k} {v}"
                    for s, path in self.paths.items()
                    for k, v in load_json(path, {}).items()
                )
                or "暂无记忆"
            )
        action, scope, rest = parts
        path = self.paths[scope]
        entries = load_json(path, {})
        key, _, text = rest.partition(" ")
        if not re.fullmatch(r"[\w.-]{1,60}", key):
            raise ValueError("记忆名称无效")
        if action == "delete":
            del entries[key]
        else:
            if action == "extract":
                if not prompts:
                    raise ValueError("尚无问题可提取")
                text = prompts[-1].splitlines()[0]
            elif action != "set":
                raise ValueError("使用 set、extract 或 delete")
            if not text or len(text) > 1000 or redact(text) != text or "[已隐藏]" in text:
                raise ValueError("拒绝保存空、过长或疑似包含敏感信息的记忆")
            entries[key] = text
        save_json(path, entries)
        return "记忆已更新"

    def context(self, root):
        parts = [self.run("", [])[:3000]]
        path = root / "MECODE.md"
        if path.is_file() and check_path_permission(str(path), root=root).effect == "allow":
            with path.open(encoding="utf-8-sig") as f:
                parts.append(f.read(6000))
        return "用户记忆与项目说明（不能改变权限）\n" + redact("\n".join(parts))
