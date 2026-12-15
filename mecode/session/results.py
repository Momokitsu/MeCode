"""当前会话的工具输出限长、持久化及分页读取。"""

import re
from pathlib import Path
from uuid import uuid4

from mecode.core.conversation import ToolResult
from mecode.security import redact
from mecode.settings import Settings
from mecode.storage import atomic_write


class ResultStore:
    def __init__(self, folder: Path, cfg: Settings):
        self.folder = folder
        self.cfg = cfg

    @property
    def max_chars(self) -> int:
        return min(self.cfg.result_chars, max(512, (self.cfg.window - self.cfg.reserve) // 3))

    def limit(self, result: ToolResult) -> ToolResult:
        """长结果使用随机标识符，模型不能借标识符访问任意文件。"""
        text = redact(result.content)
        size = self.max_chars
        if len(text) > size:
            key = uuid4().hex
            try:
                atomic_write(self.folder / (key + ".txt"), text.encode())
                note = f"完整结果 {key}，用 read_result 或 /expand 分段查看"
            except OSError:
                note = "保存长输出失败"
            text = text[: size // 2 - 60] + f"\n…{note}…\n" + text[-size // 2 + 60 :]
        return ToolResult(text, result.is_error, result.error_kind)

    def expand(self, key: str, offset: int = 0):
        if not re.fullmatch("[a-f0-9]{32}", key) or offset < 0:
            raise ValueError("结果 ID 或偏移无效")
        path = self.folder / (key + ".txt")
        if path.resolve().parent != self.folder.resolve():
            raise ValueError("结果越界")
        page = min(4000, self.max_chars - 120)
        with path.open(encoding="utf-8") as f:
            while offset:
                block = f.read(min(offset, 65536))
                if not block:
                    return ""
                offset -= len(block)
            return f.read(page)
