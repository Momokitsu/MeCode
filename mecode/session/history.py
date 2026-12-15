"""项目隔离的会话快照、恢复和用量统计。"""

import shutil
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from mecode.core.conversation import Conversation, TokenUsage
from mecode.security import clean, redact
from mecode.settings import Settings
from mecode.storage import load_json, save_json

from .context import compact, estimate, fit_messages
from .results import ResultStore


class Session(Conversation):
    """每个会话只使用一个协议。跨协议恢复时另建摘要副本。"""

    def __init__(self, cfg: Settings, sid: str | None = None, *, task_dir: Path | None = None):
        super().__init__()
        self.cfg = cfg
        self.directory = task_dir or cfg.data / "sessions"
        self.sid = self.resolve(sid) if sid else uuid4().hex[:12]
        self.path = self.directory / f"{self.sid}.json"
        self.title = ""
        self._version = None
        self.usage = dict.fromkeys(asdict(TokenUsage()), 0)
        self.partial = False
        self.cost = 0.0
        self.current = 0
        self.interrupted = False
        self.precompact = None
        if sid:
            raw = load_json(self.path, {})
            self._version = self.path.stat().st_mtime_ns
            self.title = raw["title"]
            self._history = raw["messages"]
            self.interrupted = raw["pending"]
            if raw["protocol"] != cfg.protocol:
                if self._history:
                    summary = compact(self._history + [{"role": "user", "content": "转换"}], keep=1)
                    self._history = summary[:1]
                self.sid = uuid4().hex[:12]
                self.path = self.directory / f"{self.sid}.json"
                self._version = None
                self.title += "（协议转换摘要）"
            else:
                self.usage = raw["usage"]
                self.cost = raw["cost"]
                self.partial = raw["partial"]

        self.results = ResultStore(self.folder, cfg)

    @property
    def folder(self) -> Path:
        return self.path.with_suffix("")

    def listing(self):
        files = sorted(
            self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True
        )
        for path in files:
            try:
                row = load_json(path, {})
                yield path.stem, row["protocol"], row["title"], row["pending"]
            except (OSError, KeyError, ValueError, TypeError):
                continue

    def resolve(self, sid):
        for key, *_ in self.listing():
            if sid in ("last", key):
                return key
        raise ValueError("找不到指定会话")

    def save(self, messages=None, pending=False):
        """未结束时仅保存已配对的批次，不把半段流写入磁盘。"""
        history = messages if messages is not None else self._history
        if not self.title and history:
            self.title = redact(history[0]["content"])[:60]
        if self._version is not None and (
            not self.path.exists() or self.path.stat().st_mtime_ns != self._version
        ):
            # 两个终端同时继续同一会话时停止保存，避免用旧历史覆盖新一轮回复。
            raise ValueError("会话已在其他终端修改，请重新 /resume 或 /new")
        save_json(
            self.path,
            dict(
                title=redact(self.title),
                messages=clean(history),
                protocol=self.cfg.protocol,
                pending=pending,
                usage=self.usage,
                partial=self.partial,
                cost=self.cost,
            ),
        )
        self._version = self.path.stat().st_mtime_ns

    def account(self, usage, final):
        for key, value in asdict(usage).items():
            self.usage[key] += value or 0
            self.partial |= value is None or not final
        cfg = self.cfg
        cached = usage.cache_hit_tokens or 0
        price = cfg.input_price if cfg.cache_price is None else cfg.cache_price
        self.cost += (
            max(0, (usage.prompt_tokens or 0) - cached) * cfg.input_price
            + cached * price
            + (usage.completion_tokens or 0) * cfg.output_price
        ) / 1e6

    def fit(self, messages: list[dict], overhead: int, token=None, manual=False) -> list[dict]:
        messages, self.current = fit_messages(
            messages,
            overhead,
            self.cfg.window - self.cfg.reserve,
            manual=manual,
            before_compact=(lambda: self.precompact(token)) if self.precompact else None,
        )
        return messages

    @property
    def history_tokens(self) -> int:
        return estimate(self._history)

    def replace_history(self, messages: list[dict]) -> None:
        """写入成功才切换内存历史，避免并发保存冲突导致误清空。"""
        self.save(messages)
        super().replace_history(messages)

    def compact_history(self, token) -> None:
        self.replace_history(self.fit(self._history, 0, token, manual=True))

    def delete(self, sid: str) -> None:
        """调用者确认后，只清理已识别且非当前的会话目录。"""
        if self.resolve(sid) != sid or self.sid == sid:
            raise ValueError("只能删除指定的非当前会话")
        path = self.directory / (sid + ".json")
        folder = path.with_suffix("")
        if folder.exists():
            if folder.resolve() != folder or folder.parent != self.directory:
                raise ValueError("拒绝清理链接目录")
            shutil.rmtree(folder)
        path.unlink()
