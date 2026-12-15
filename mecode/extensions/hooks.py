"""执行明确授权的生命周期事件，后台反馈不直接写终端。"""

import json
import threading
from fnmatch import fnmatchcase

from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.permissions import decide_bash_permission
from mecode.security import redact
from mecode.tools.bash import bash

EVENTS = {
    "SessionStart",
    "SessionEnd",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "PostToolUseFailure",
    "PreCompact",
    "Stop",
    "SubAgentStart",
    "SubAgentStop",
}


class Hooks:
    """只运行启动时逐项确认的命令，不将模型字符串插入 Shell。"""

    def __init__(self, cfg, approve, notify):
        self.cfg = cfg
        self.enabled = []
        self.notify = notify
        self.plan = False
        self.feedback = []
        self.lock = threading.Lock()
        for rule in cfg.hooks:
            event, command = rule["event"], rule["command"]
            if (
                event not in EVENTS
                or type(rule.get("timeout", 5)) is not int
                or not 1 <= rule.get("timeout", 5) <= 60
            ):
                raise ValueError("Hook 事件或超时无效")
            if not isinstance(rule.get("match", "*"), str) or not isinstance(
                rule.get("contains", ""), str
            ):
                raise ValueError("Hook 条件无效")
            if decide_bash_permission(command, cfg.rules).effect != "deny" and approve(
                "bash", {"command": command}, f"本次运行自动执行 Hook {rule!r}，接收脱敏事件数据"
            ):
                self.enabled.append(rule)

    def emit(self, event: str, name="", token=None, **details):
        if self.plan or not self.enabled:
            return
        token = token or CancellationToken()
        payload = redact(json.dumps(dict(event=event, name=name, **details), ensure_ascii=False))[
            :32000
        ]
        for rule in self.enabled:
            if (
                rule["event"] != event
                or not fnmatchcase(name, rule.get("match", "*"))
                or rule.get("contains", "") not in payload
            ):
                continue
            try:
                output, code = bash(
                    rule["command"],
                    rule.get("timeout", 5),
                    root=self.cfg.root,
                    cancel_token=token,
                    stdin_text=payload,
                )
                message = f"Hook {event} ({code}) {redact(output)[:500]}"
            except AgentCancelled:
                raise
            except Exception as exc:
                code, message = 1, f"Hook {event} 失败 {type(exc).__name__}"
            # 后台任务不操作终端，也不在审批期间抢键盘。
            if threading.current_thread() is threading.main_thread():
                self.notify(message)
            else:
                with self.lock:
                    self.feedback = [*self.feedback[-19:], message]
            if code and event in {"UserPromptSubmit", "PreToolUse", "PreCompact", "SubAgentStart"}:
                raise ValueError(f"Hook 阻止 {event}")
