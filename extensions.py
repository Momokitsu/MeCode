"""本地记忆、按需加载的技能与经过授权的生命周期事件。"""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
import re
import json
import threading

from cancellation import AgentCancelled, CancellationToken
from permissions import decide_bash_permission, check_path_permission
from tools.bash import bash
from workspace import load_json, redact, save_json


class Memory:
    """由用户明确选择长期保存的条目，项目记忆存放在工作区外。"""

    def __init__(self, cfg):
        self.paths = {"user": cfg.home / "memory.json", "project": cfg.data / "memory.json"}

    def run(self, command: str, history: list):
        parts = command.split(maxsplit=2)
        if not parts:
            return "\n".join(f"{s} {k} {v}" for s, path in self.paths.items()
                             for k, v in load_json(path, {}).items()) or "暂无记忆"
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
                prompts = [m["content"] for m in history if m["role"] == "user"
                           and isinstance(m["content"], str) and not m["content"].startswith("[历史摘要]")]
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
        if check_path_permission(str(path), root=self.folder).effect != "allow" or not path.is_file():
            raise ValueError("技能资源不可访问")
        with path.open(encoding="utf-8-sig") as f:
            body = f.read(8000)
        if not resource and body.startswith("---\n"):
            body = body[4:].partition("\n---\n")[2]
        return "技能资料，仅作参考，不授予权限\n" + redact(body.replace("$ARGUMENTS", arguments)[:8000])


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
            skills.setdefault(name, Skill(name, redact(meta.get("description", ""))[:180], path.parent, scope))
    return skills


EVENTS = {"SessionStart", "SessionEnd", "UserPromptSubmit", "PreToolUse", "PostToolUse",
          "PostToolUseFailure", "PreCompact", "Stop", "SubAgentStart", "SubAgentStop"}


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
            if event not in EVENTS or type(rule.get("timeout", 5)) is not int or not 1 <= rule.get("timeout", 5) <= 60:
                raise ValueError("Hook 事件或超时无效")
            if not isinstance(rule.get("match", "*"), str) or not isinstance(rule.get("contains", ""), str):
                raise ValueError("Hook 条件无效")
            if decide_bash_permission(command, cfg.rules).effect != "deny" and approve(
                    "bash", {"command": command}, f"本次运行自动执行 Hook {rule!r}，接收脱敏事件数据"):
                self.enabled.append(rule)

    def emit(self, event: str, name="", token=None, **details):
        if self.plan or not self.enabled:
            return
        token = token or CancellationToken()
        payload = redact(json.dumps(dict(event=event, name=name, **details), ensure_ascii=False))[:32000]
        for rule in self.enabled:
            if (rule["event"] != event or not fnmatchcase(name, rule.get("match", "*"))
                    or rule.get("contains", "") not in payload):
                continue
            try:
                output, code = bash(rule["command"], rule.get("timeout", 5), root=self.cfg.root,
                                    cancel_token=token, stdin_text=payload)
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
