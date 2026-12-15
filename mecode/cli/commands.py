"""斜杠命令的注册、帮助、补全和执行，不负责创建会话资源。"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING

from mecode.core.conversation import AgentMode
from mecode.permissions import decide_bash_permission
from mecode.security import redact
from mecode.team.worktrees import git

if TYPE_CHECKING:
    from .console import ConsoleSession


@dataclass(frozen=True)
class Command:
    usage: str
    handler: Callable[[ConsoleSession, str], str | None]
    aliases: tuple[str, ...] = ()


def resolve(name: str) -> str:
    key = name.lower().lstrip("/")
    key = ALIASES.get(key, key)
    if key not in COMMANDS:
        raise ValueError("未知命令，使用 /help")
    return key


def execute(app: ConsoleSession, line: str) -> str | None:
    """本地结果直接交给 UI。仅普通输入和显式加载的技能送入主模型。"""
    if not line.startswith("/"):
        return line
    parts = line.split(maxsplit=1)
    name = resolve(parts[0])
    args = parts[1].strip() if len(parts) > 1 else ""
    if name == "skills" and args:
        key, _, params = args.partition(" ")
        if key not in app.skills:
            raise ValueError("找不到技能，使用 /skills 查看列表")
        return app.skills[key].load(params)
    text = COMMANDS[name].handler(app, args)
    if text:
        app.ui.show_status(text)
    return None


def cmd_exit(app: ConsoleSession, args: str) -> None:
    raise EOFError()


def cmd_help(app: ConsoleSession, args: str) -> str:
    names = [resolve(args)] if args else COMMANDS
    rows = []
    for name in names:
        command = COMMANDS[name]
        aliases = " ".join("/" + alias for alias in command.aliases)
        rows.append(f"/{name} {command.usage} {aliases}".rstrip())
    return "\n".join(rows)


def cmd_plan(app: ConsoleSession, args: str) -> None:
    app.set_mode(AgentMode.PLAN)


def cmd_do(app: ConsoleSession, args: str) -> None:
    app.set_mode(AgentMode.DEFAULT)


def cmd_new(app: ConsoleSession, args: str) -> str:
    return app.switch()


def cmd_resume(app: ConsoleSession, args: str) -> str:
    return app.switch(args or "last")


def cmd_doctor(app: ConsoleSession, args: str) -> str:
    packages = " ".join(
        f"{p}={version(p)}" for p in ("openai", "anthropic", "mcp", "prompt-toolkit")
    )
    return (
        f"Python {sys.version.split()[0]} {packages}\n工作区 {app.cfg.root}\n"
        f"项目数据 {app.cfg.data}\n会话 {app.session.sid} · {app.cfg.protocol}\n"
        f"{app.services.status()}\n{app.team.summary().splitlines()[0]}"
    )


def cmd_clear(app: ConsoleSession, args: str) -> str:
    app.session.replace_history([])
    app.ui.last_result = ""
    return "已清空上下文"


def cmd_compact(app: ConsoleSession, args: str) -> str:
    app.session.compact_history(app.token)
    return app.context()


def cmd_context(app: ConsoleSession, args: str) -> str:
    return app.context()


def cmd_usage(app: ConsoleSession, args: str) -> str:
    s = app.session
    cost = f"{s.cost:.6f}" if app.cfg.input_price or app.cfg.output_price else "未配置单价"
    return f"累计 {s.usage} 估算费用 {cost}" + ("（统计不完整）" if s.partial else "")


def cmd_model(app: ConsoleSession, args: str) -> str:
    if args:
        if app.team.has_active():
            raise ValueError("请先结束子任务")
        app.adapter.close()
        app.cfg.model = app.ui.model = args
    return f"{app.cfg.protocol} {app.cfg.model}"


def cmd_tools(app: ConsoleSession, args: str) -> str:
    return " ".join(t.get("function", t)["name"] for t in app.definitions())


def cmd_memory(app: ConsoleSession, args: str) -> str:
    if args and app.mode.mode is AgentMode.PLAN:
        raise ValueError("请在执行模式下更改记忆")
    return app.memory.run(args, app.session.user_prompts)


def cmd_skills(app: ConsoleSession, args: str) -> str:
    return app.catalog() or "无技能"


def cmd_hooks(app: ConsoleSession, args: str) -> str:
    return str(app.hooks.enabled) + "\n" + "\n".join(app.hooks.feedback)


def cmd_expand(app: ConsoleSession, args: str) -> str:
    key, _, offset = args.partition(" ")
    return app.session.results.expand(key, int(offset or 0)) if key else app.ui.last_result


def cmd_history(app: ConsoleSession, args: str) -> str:
    action, _, value = args.partition(" ")
    if action == "rename" and value:
        app.session.title = redact(value)[:100]
        app.session.save()
    elif action == "delete":
        sid = app.session.resolve(value)
        if sid == app.session.sid:
            raise ValueError("请先 /new 再删除旧会话")
        if app.approve("delete", {"id": sid}, "删除该会话及结果和检查点"):
            app.session.delete(sid)
    return (
        "\n".join(
            f"{sid} {p} {title} {'未完成' if pending else ''}"
            for sid, p, title, pending in app.session.listing()
        )
        or "暂无历史"
    )


def cmd_permissions(app: ConsoleSession, args: str) -> str:
    action, _, command = args.partition(" ")
    rules = app.registry.allowed_bash_commands
    if action == "allow":
        app.require_default()
        if decide_bash_permission(command, app.cfg.rules).effect == "deny":
            raise ValueError("禁止覆盖危险命令或拒绝规则")
        if app.approve("session", {"bash": command}, "本会话内重复允许完全相同的命令"):
            rules.add(command)
    elif action == "revoke":
        rules.discard(command)
    elif action == "clear":
        rules.clear()
    return f"{app.mode.mode.value} 固定规则 {app.cfg.rules} 临时允许 {sorted(rules)}"


def cmd_mcp(app: ConsoleSession, args: str) -> str:
    action, _, name = args.partition(" ")
    if action in {"enable", "reconnect"}:
        app.require_default()
        app.registry.visible_mcp = None
        return app.services.start(name)
    if action == "find":
        app.require_default()
        return app.find_mcp({"query": name}).content
    if action == "disable":
        app.services.stop(name)
    return app.services.status()


def cmd_agents(app: ConsoleSession, args: str) -> str:
    if args == "close":
        app.team.close()
        return "已关闭团队，/new 可重新建立"
    if args:
        parts = args.split(maxsplit=2)
        if (parts[0], len(parts)) not in {("add", 3), ("remove", 2)}:
            raise ValueError(COMMANDS["agents"].usage)
        return app.team.member(*parts)
    return str(app.team.members)


def cmd_tasks(app: ConsoleSession, args: str) -> str:
    action, _, rest = args.partition(" ")
    rest = rest.strip()
    team = app.team
    count = {"run": 3, "add": 3, "claim": 2, "send": 2, "wait": 1}.get(action)
    # 消息和任务目标可以包含空格，其余字段只接受单个参数。
    maxsplit = count - 1 if count and action in {"run", "add", "send"} else -1
    parts = rest.split(maxsplit=maxsplit)
    if count and len(parts) != count:
        raise ValueError(COMMANDS["tasks"].usage)
    if action == "cancel":
        team.cancel(rest or "all")
    elif action == "show":
        return team.summary(rest or "all")
    elif action:
        app.require_default()
        if action in {"run", "add"}:
            who, deps, goal = parts
            member, _, tree = who.partition(":")
            key = team.submit(
                goal, "" if member == "-" else member, () if deps == "-" else deps.split(","), tree
            )
            if action == "run":
                with app.ui.watch_cancel(app.token):
                    return team.wait(key, app.token, app.approve)
        elif action == "claim":
            team.claim(*parts)
        elif action == "send":
            return team.send(*parts)
        elif action == "review":
            team.review(app.approve)
        elif action == "wait":
            with app.ui.watch_cancel(app.token):
                return team.wait(rest, app.token, app.approve)
        else:
            raise ValueError(COMMANDS["tasks"].usage)
    return team.summary()


def cmd_changes(app: ConsoleSession, args: str) -> str:
    if args == "diff":
        return git(app.cfg.root, "diff", "--no-ext-diff", "--no-textconv", "HEAD") or "没有跟踪差异"
    rows = [r["diff"] for r in app.registry.changes.records]
    return "\n".join(rows) + "\n" + git(app.cfg.root, "status", "--short", check=False)


def cmd_undo(app: ConsoleSession, args: str) -> str:
    app.require_default()
    changes = app.registry.changes
    if changes.records and app.approve(
        "undo", {"path": changes.records[-1]["path"]}, "撤销最近一次修改"
    ):
        return changes.undo()
    return "未撤销"


def cmd_worktree(app: ConsoleSession, args: str) -> str:
    action, _, name = args.partition(" ")
    if action and action not in {"list", "diff"}:
        app.require_default()
        if app.team.has_active(tree=name):
            raise ValueError("任务仍在使用工作树")
        if not app.approve(
            "worktree", {"action": action, "name": name}, "修改 Git 工作树或快进集成"
        ):
            return "未执行"
    return app.trees.run(action or "list", name)


# 名称、处理函数、帮助和别名在同一处维护，避免补全列表和实现不一致。
COMMANDS = {
    "doctor": Command("检查工作区与依赖版本", cmd_doctor),
    "help": Command("[命令] 查看帮助", cmd_help, ("?",)),
    "exit": Command("退出", cmd_exit, ("q", "quit")),
    "clear": Command("清空当前对话上下文", cmd_clear),
    "new": Command("新建会话", cmd_new),
    "compact": Command("本地摘要", cmd_compact),
    "context": Command("查看上下文预算", cmd_context),
    "history": Command("[rename 标题 | delete ID]", cmd_history),
    "resume": Command("[ID | last]", cmd_resume),
    "memory": Command("[set|extract|delete user|project 键 [内容]]", cmd_memory),
    "model": Command("[模型名]", cmd_model),
    "tools": Command("查看当前可用工具", cmd_tools),
    "mcp": Command("[enable|disable|reconnect 名称 | find 关键词]", cmd_mcp),
    "permissions": Command("[allow|revoke 完整 Bash 命令 | clear]", cmd_permissions),
    "usage": Command("查看会话累计消耗", cmd_usage),
    "plan": Command("进入规划模式", cmd_plan),
    "do": Command("进入执行模式", cmd_do),
    "skills": Command("[名称 参数] 加载并请求模型", cmd_skills, ("use",)),
    "hooks": Command("查看已确认的事件命令", cmd_hooks),
    "agents": Command("[add 名称 提示词 | remove 名称 | close]", cmd_agents, ("team",)),
    "tasks": Command(
        "[run|add 成员[:工作树] 依赖ID列表或- 目标 | claim ID 成员 | wait|show|cancel ID | send ID 消息 | review]",
        cmd_tasks,
    ),
    "changes": Command("[diff] 查看修改记录或 Git 差异", cmd_changes),
    "undo": Command("安全撤销最近一次文件修改", cmd_undo),
    "worktree": Command("[list | create|diff|merge|remove 名称]", cmd_worktree),
    "expand": Command("[结果ID [字符偏移]]", cmd_expand),
}
ALIASES = {alias: key for key, command in COMMANDS.items() for alias in command.aliases}
