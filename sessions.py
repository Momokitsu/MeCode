"""完整消息检查点、上下文预算和项目隔离的会话文件。"""

from dataclasses import asdict
import json
import re
from uuid import uuid4

from conversation import Conversation, ToolResult, TokenUsage
from workspace import Settings, atomic_write, load_json, redact, save_json


def estimate(value) -> int:
    """以 UTF-8 字节数估算，包含工具定义与 JSON 开销，实际费用只用 SDK 数据。"""
    return len(json.dumps(value, ensure_ascii=False).encode()) // 2 + 8


def clean(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: ("[已隐藏]" if isinstance(v, str) and re.fullmatch(r"(?i)(api[_-]?key|password|secret|access_token|authorization)", k)
                    else clean(v)) for k, v in value.items()}
    return value


def compact(messages: list[dict], *, keep=2, limit=1600) -> list[dict]:
    """只在普通用户问题或完整工具批次的边界切分，摘要不复制签名或思考。"""
    starts = [i for i, m in enumerate(messages)
              if m["role"] == "user" and isinstance(m["content"], str)
              and not m["content"].startswith("[历史摘要]\n")]
    if len(starts) > keep:
        cut = starts[-keep]
    elif keep == 1:
        # 超长单轮内保留本轮目标及最后一个完整工具批次。
        batches = [i for i, m in enumerate(messages) if m["role"] == "assistant"
                   and (m.get("tool_calls") or isinstance(m["content"], list) and
                        any(b["type"] == "tool_use" for b in m["content"]))]
        if len(batches) < 2:
            return messages
        cut = batches[-1]
    else:
        return messages
    lines = []
    for m in messages[:cut]:
        body = m["content"] or ""
        if isinstance(body, list):
            body = " ".join(str(b.get("text") or b.get("name") or b.get("content", ""))[:180]
                            for b in body if b["type"] in ("text", "tool_use", "tool_result"))
        for call in m.get("tool_calls", []):
            body += " " + call["function"]["name"]
        lines.append(m["role"] + " " + body.removeprefix("[历史摘要]\n")[:480])
    summary = "\n".join(lines)
    if len(summary) > limit:
        summary = summary[:limit // 3] + "\n…\n" + summary[-limit * 2 // 3:]
    if starts and cut > starts[-1]:
        summary += "\n当前目标 " + messages[starts[-1]]["content"][:500]
    return [{"role": "user", "content": "[历史摘要]\n" + summary}, *messages[cut:]]


class Session(Conversation):
    """每个会话只使用一个协议。跨协议恢复时另建摘要副本。"""

    def __init__(self, cfg: Settings, sid: str | None = None):
        super().__init__()
        self.cfg = cfg
        self.directory = cfg.data / "sessions"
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

    @property
    def folder(self):
        return self.path.with_suffix("")

    def listing(self):
        files = sorted(self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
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
        if self._version is not None and (not self.path.exists() or self.path.stat().st_mtime_ns != self._version):
            # 两个终端同时继续同一会话时停止保存，避免用旧历史覆盖新一轮回复。
            raise ValueError("会话已在其他终端修改，请重新 /resume 或 /new")
        save_json(self.path, dict(title=redact(self.title), messages=clean(history),
                                 protocol=self.cfg.protocol, pending=pending, usage=self.usage,
                                 partial=self.partial, cost=self.cost))
        self._version = self.path.stat().st_mtime_ns

    def account(self, usage, final):
        for key, value in asdict(usage).items():
            self.usage[key] += value or 0
            self.partial |= value is None or not final
        cfg = self.cfg
        cached = usage.cache_hit_tokens or 0
        price = cfg.input_price if cfg.cache_price is None else cfg.cache_price
        self.cost += (max(0, (usage.prompt_tokens or 0) - cached) * cfg.input_price
                      + cached * price + (usage.completion_tokens or 0) * cfg.output_price) / 1e6

    def fit(self, messages, overhead, token=None, manual=False):
        """在副本上计算。无法满足预算时保留原始历史，阻止超限请求。"""
        budget = self.cfg.window - self.cfg.reserve
        candidate = messages
        if manual or overhead + estimate(candidate) > budget:
            if self.precompact:
                self.precompact(token)
            for keep in (2, 1, 1):
                candidate = compact(candidate, keep=keep, limit=min(1600, max(256, budget // 5)))
                if overhead + estimate(candidate) <= budget:
                    break
        self.current = overhead + estimate(candidate)
        if self.current > budget:
            raise ValueError("上下文不足，历史已保留。请缩短问题、减少工具或增加窗口")
        return candidate

    def limit(self, result: ToolResult) -> ToolResult:
        """长结果使用随机标识符，模型不能借标识符访问任意文件。"""
        text = redact(result.content)
        size = min(self.cfg.result_chars, max(512, (self.cfg.window - self.cfg.reserve) // 3))
        if len(text) > size:
            key = uuid4().hex
            try:
                atomic_write(self.folder / (key + ".txt"), text.encode())
                note = f"完整结果 {key}，用 read_result 或 /expand 分段查看"
            except OSError:
                note = "保存长输出失败"
            text = text[:size // 2 - 60] + f"\n…{note}…\n" + text[-size // 2 + 60:]
        return ToolResult(text, result.is_error, result.error_kind)

    def expand(self, key: str, offset: int = 0):
        if not re.fullmatch("[a-f0-9]{32}", key) or offset < 0:
            raise ValueError("结果 ID 或偏移无效")
        path = self.folder / (key + ".txt")
        if path.resolve().parent != self.folder.resolve():
            raise ValueError("结果越界")
        page = min(4000, self.cfg.result_chars - 120, max(392, (self.cfg.window - self.cfg.reserve) // 3 - 120))
        with path.open(encoding="utf-8") as f:
            while offset:
                block = f.read(min(offset, 65536))
                if not block:
                    return ""
                offset -= len(block)
            return f.read(page)
