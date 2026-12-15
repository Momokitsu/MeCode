"""按会话跟踪已读文件版本，审批前预览，按修改后内容校验撤销。"""

import difflib
import hashlib
from pathlib import Path
from threading import Lock

from mecode.core.conversation import ToolResult
from mecode.permissions import check_path_permission, resolve_permission_target
from mecode.security import redact
from mecode.storage import atomic_write, load_json, save_json, snapshot


def digest(data: bytes | None) -> str | None:
    return None if data is None else hashlib.sha256(data).hexdigest()


def difference(path, old: str, new: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), f"a/{path}", f"b/{path}", lineterm=""
        )
    )[:12000]


class Changes:
    """检查点只记录内置写操作，绝不使用 Git reset 恢复工作区。"""

    def __init__(self, root: Path, folder: Path):
        # 写入目标已经解析为长路径，生成相对路径时根目录也要使用同一种形式。
        self.root = root.resolve(strict=True)
        self.file = folder / "changes.json"
        self.records = load_json(self.file, [])
        self.versions = folder / "versions.json"
        self.reads = {Path(k): v for k, v in load_json(self.versions, {}).items()}
        self.lock = Lock()

    def _save_versions(self):
        save_json(self.versions, {str(k): v for k, v in self.reads.items()})

    def observe(self, path: Path, before: bytes | None):
        with self.lock:
            if snapshot(path) != before:
                raise ValueError("读取期间文件发生变化，请重读")
            self.reads[path] = digest(before)
            self._save_versions()

    def prepare(self, name, args):
        """先计算候选内容，审批和落盘使用相同字节。"""
        path = resolve_permission_target(args["path"], allow_missing=name == "write_file")
        raw = snapshot(path)
        if path in self.reads and digest(raw) != self.reads[path]:
            raise ValueError("上次读取后文件已改变，请先重读")
        old = (raw or b"").decode("utf-8")
        if "\0" in old or redact(old) != old.replace("\r\n", "\n"):
            raise ValueError("拒绝备份二进制文件或包含敏感内容的文件")
        if name == "edit_file":
            needle = args["old_string"]
            start = old.find(needle)
            if start == -1 or old.find(needle, start + 1) >= 0:
                raise ValueError("原文不存在或不唯一，请重读")
            new = old.replace(needle, args["new_string"], 1)
        else:
            new = args["content"]
        data = new.encode()
        if len(data) > 8388608 or redact(new) != new.replace("\r\n", "\n"):
            raise ValueError("写入内容过大或包含敏感信息")
        diff = difference(path.relative_to(self.root), old, new)
        return path, raw, data, diff

    def apply(self, prepared, args, token) -> ToolResult:
        path, raw, data, diff = prepared
        if resolve_permission_target(args["path"], allow_missing=True) != path:
            raise ValueError("审批后路径发生变化")
        if snapshot(path) != raw:
            raise ValueError("审批时目标发生变化，请重读")
        record = dict(
            path=str(path),
            before=None if raw is None else raw.decode(),
            after=digest(data),
            diff=diff,
            pending=True,
        )
        # 先持久化恢复信息，异常退出时只有匹配 after 才允许撤销。
        save_json(self.file, [*self.records[-19:], record])
        try:
            atomic_write(path, data, expected=raw, token=token)
        except BaseException:
            if snapshot(path) != data:
                save_json(self.file, self.records)
            raise
        self.records = [*self.records[-19:], record]
        self.reads[path] = record["after"]
        try:
            # 新文件的撤销涉及删除，除了摘要还需证明是同一个文件。
            record["identity"] = path.stat().st_ino
            record["pending"] = False
            save_json(self.file, self.records)
            self._save_versions()
        except OSError:
            return ToolResult(f"已写入 {path}，版本索引保存失败，请重读", True)
        return ToolResult(f"成功写入 {len(data)} 字节到 {path}\n{diff}")

    def undo(self) -> str:
        if not self.records:
            return "没有可撤销的修改"
        item = self.records[-1]
        path = Path(item["path"])
        if (
            check_path_permission(str(path), root=self.root).effect != "allow"
            or path.resolve(strict=True) != path
        ):
            raise ValueError("撤销路径检查失败")
        current = snapshot(path)
        if digest(current) != item["after"]:
            raise ValueError("目标已被修改，拒绝撤销")
        if item["before"] is None:
            if item.get("pending") or path.stat().st_ino != item.get("identity"):
                raise ValueError("无法确认新文件身份，拒绝删除")
            path.unlink()
        else:
            atomic_write(path, item["before"].encode(), expected=current)
        self.reads.pop(path, None)
        self._save_versions()
        self.records.pop()
        # 原子恢复生成新的文件标识，允许继续撤销同一文件的上一次写入。
        if item["before"] is not None:
            for earlier in reversed(self.records):
                if earlier["path"] == str(path):
                    if earlier["after"] == digest(item["before"].encode()):
                        earlier["identity"] = path.stat().st_ino
                    break
        save_json(self.file, self.records)
        return f"已撤销 {path}"
