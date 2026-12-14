"""本地命令表和当前终端会话。只有显式技能调用会转换成主模型输入。"""

import shutil
import sys
from importlib.metadata import version

from cancellation import CancellationToken
from changes import Changes
from conversation import AgentMode, ToolResult
from extensions import discover, Memory, Hooks
from permissions import decide_bash_permission
from prompts import ModeState, build_stable_system_prompt
from sessions import Session, estimate
from tasks import Team
from tools.registry import build_tools
from workspace import redact
from worktrees import Worktrees, git

HELP = {
    "doctor": "检查工作区与依赖版本",
    "help": "[命令] 查看帮助", "exit": "退出", "clear": "清空当前对话上下文", "new": "新建会话",
    "compact": "本地摘要", "context": "查看上下文预算", "history": "[rename 标题 | delete ID]",
    "resume": "[ID | last]", "memory": "[set|extract|delete user|project 键 [内容]]",
    "model": "[模型名]", "tools": "查看当前可用工具", "mcp": "[enable|disable|reconnect 名称 | find 关键词]",
    "permissions": "[allow|revoke 完整 Bash 命令 | clear]", "usage": "查看会话累计消耗",
    "plan": "进入规划模式", "do": "进入执行模式", "skills": "[名称 参数] 加载并请求模型",
    "hooks": "查看已确认的事件命令", "agents": "[add 名称 提示词 | remove 名称 | close]",
    "tasks": "[run|add 成员[:工作树] 依赖ID列表或- 目标 | claim ID 成员 | wait|show|cancel ID | send ID 消息 | review]",
    "changes": "[diff] 查看修改记录或 Git 差异", "undo": "安全撤销最近一次文件修改",
    "worktree": "[list | create|diff|merge|remove 名称]", "expand": "[结果ID [字符偏移]]",
}
ALIASES = {"q": "exit", "quit": "exit", "?": "help", "use": "skills", "team": "agents"}


class ConsoleSession:
    """绑定本地命令所依赖的资源，切换会话同时撤销临时授权、取消旧任务。"""

    def __init__(self, cfg, ui, adapter, registry, services, resume=None):
        self.cfg, self.ui, self.adapter = cfg, ui, adapter
        self.registry, self.services = registry, services
        self.mode = ModeState()
        self.token = CancellationToken()
        self.memory = Memory(cfg)
        self.trees = Worktrees(cfg)
        self.skills = discover(cfg)
        self.hooks = Hooks(cfg, self.approve, ui._show_status)
        self.team = None
        self.ui.commands = ["/" + name for name in (*HELP, *ALIASES)]
        self.switch(resume)
        self._register()

    def switch(self, sid=None):
        session = Session(self.cfg, sid)
        changes = Changes(self.cfg.root, session.folder)
        if self.team:
            self.close()
        self.session = session
        self.ui.last_result = ""
        self.ui.history = type(self.ui.history)()
        self.registry.sessions.clear()
        self.registry.visible_mcp = None
        self.registry.changes = changes
        self.registry.limit = session.limit
        self.registry.hook = self.hooks.emit
        session.precompact = lambda token: self.hooks.emit("PreCompact", token=token)
        self.team = Team(self.cfg, self.adapter, self.trees, self.hooks, session.folder / "agents")
        self.hooks.emit("SessionStart", session.sid)
        if session.interrupted:
            self.ui._show_status("已恢复异常退出检查点，请核对副作用，未自动重试")
        return f"会话 {session.sid} {session.title}"

    def close(self):
        self.team.close()
        self.hooks.emit("SessionEnd", self.session.sid)

    def approve(self, name, args, reason):
        return self.ui.request_tool_approval(name, args, reason, cancel_token=self.token,
                                             **self.registry.approval_details(name))

    def _register(self):
        string = {"type": "string"}
        add = self.registry.add
        add("read_result", "分页读取本会话长结果，offset 按字符计",
            {"id": string, "offset": {"type": "integer", "minimum": 0}}, ["id"],
            lambda a, **kw: ToolResult(self.session.expand(a["id"], a.get("offset", 0))))
        if self.skills:
            add("load_skill", "按名称加载技能或所属资源文件",
                {"name": string, "arguments": string, "resource": string}, ["name"],
                lambda a, **kw: ToolResult(self.skills[a["name"]].load(a.get("arguments", ""), a.get("resource", ""))))
        add("find_mcp", "按关键词筛选外部工具，下一次请求提供最多 12 个匹配定义。",
            {"query": string}, ["query"], self.find_mcp)
        add("delegate", "分配子任务。默认只读，指定已有工作树可申请编辑。默认同步。",
            {"goal": string, "member": string, "tree": string, "background": {"type": "boolean"},
             "dependencies": {"type": "array", "items": string}}, ["goal"], self.delegate, ask=True)
        add("task_status", "查看子任务结果及成员", {"id": string}, [],
            lambda a, **kw: ToolResult(str(self.team.members) + "\n" + self.team.summary(a.get("id", "all"))))

    def find_mcp(self, args, **kwargs):
        query = args["query"].casefold()
        matches = [name for name, tool in self.registry.tools.items()
                   if tool.get("source") == "mcp" and tool["is_available"]()
                   and query in (name + " " + tool["description"]).casefold()]
        self.registry.visible_mcp = set(matches[:12])
        return ToolResult(f"共 {len(matches)} 项，已加载 {matches[:12]}")

    def delegate(self, args, *, cancel_token):
        key = self.team.submit(args["goal"], args.get("member", "reader"),
                               args.get("dependencies", ()), args.get("tree", ""))
        if args.get("background"):
            return ToolResult(f"已安排后台任务 {key}")
        return ToolResult(self.team.wait(key, cancel_token, self.approve))

    def catalog(self):
        return "\n".join(f"{s.name} ({s.scope}) {s.description}" for s in self.skills.values())[:2500]

    def definitions(self):
        external = [t for t in self.registry.tools.values() if t.get("source") == "mcp" and t["is_available"]()]
        if self.registry.visible_mcp is None and (len(external) > 12 or estimate(
                [(t["description"], t["input_schema"]) for t in external]) > self.cfg.window // 4):
            self.registry.visible_mcp = set()
        return build_tools(self.cfg.protocol, mode=self.mode.mode, registry=self.registry)

    def context(self):
        used = estimate(self.session._history) + estimate(self.definitions()) + estimate(
            [build_stable_system_prompt(), self.memory.context(self.cfg.root), self.catalog()])
        return f"上下文约 {used}/{self.cfg.window}，预留输出 {self.cfg.reserve}"

    def execute(self, line):
        """返回待发给模型的文本，纯本地操作返回 None。"""
        if not line.startswith("/"):
            return line
        first, _, args = line[1:].partition(" ")
        name = ALIASES.get(first.lower(), first.lower())
        args = args.strip()
        if name not in HELP:
            raise ValueError("未知命令，使用 /help")
        if name == "exit":
            raise EOFError()
        if name == "skills" and args:
            key, _, params = args.partition(" ")
            return self.skills[key].load(params)
        if name == "help":
            key = args.lstrip("/")
            keys = [ALIASES.get(key, key)] if args else HELP
            text = "\n".join(f"/{key} {HELP[key]}" for key in keys) + f"\n别名 {ALIASES}"
        elif name == "doctor":
            packages = " ".join(f"{p}={version(p)}" for p in ("openai", "anthropic", "mcp", "prompt-toolkit"))
            text = (f"Python {sys.version.split()[0]} {packages}\n工作区 {self.cfg.root}\n"
                    f"项目数据 {self.cfg.data}\n会话 {self.session.sid} · {self.cfg.protocol}\n"
                    f"{self.services.status()}\n{self.team.summary().splitlines()[0]}")
        elif name in {"plan", "do"}:
            mode = AgentMode.PLAN if name == "plan" else AgentMode.DEFAULT
            if self.mode.set_mode(mode):
                self.hooks.plan = mode == AgentMode.PLAN
                if self.hooks.plan:
                    self.team.cancel()
                self.ui.set_mode(mode)
            return None
        elif name in {"new", "resume"}:
            text = self.switch(None if name == "new" else args or "last")
        elif name == "clear":
            self.session._history.clear()
            self.ui.last_result = ""
            self.session.save()
            text = "已清空上下文"
        elif name == "compact":
            history = self.session._history
            self.session._history = self.session.fit(history, 0, self.token, manual=True)
            self.session.save()
            text = self.context()
        elif name == "context":
            text = self.context()
        elif name == "usage":
            s = self.session
            cost = f"{s.cost:.6f}" if self.cfg.input_price or self.cfg.output_price else "未配置单价"
            text = f"累计 {s.usage} 估算费用 {cost}" + ("（统计不完整）" if s.partial else "")
        elif name == "model":
            if args:
                if any(t.status in {"waiting", "running"} for t in self.team.tasks.values()):
                    raise ValueError("请先结束子任务")
                self.adapter.close()
                self.cfg.model = self.ui.model = args
            text = f"{self.cfg.protocol} {self.cfg.model}"
        elif name == "tools":
            text = " ".join(t.get("function", t)["name"] for t in self.definitions())
        elif name == "memory":
            if args and self.mode.mode is AgentMode.PLAN:
                raise ValueError("请在执行模式下更改记忆")
            text = self.memory.run(args, self.session._history)
        elif name == "skills":
            text = self.catalog() or "无技能"
        elif name == "hooks":
            text = str(self.hooks.enabled) + "\n" + "\n".join(self.hooks.feedback)
        elif name == "expand":
            key, _, offset = args.partition(" ")
            text = self.session.expand(key, int(offset or 0)) if key else self.ui.last_result
        else:
            text = getattr(self, "cmd_" + name)(args)
        if text:
            self.ui._show_status(str(text))

    def cmd_history(self, args):
        action, _, value = args.partition(" ")
        if action == "rename" and value:
            self.session.title = redact(value)[:100]
            self.session.save()
        elif action == "delete":
            sid = self.session.resolve(value)
            if sid == self.session.sid:
                raise ValueError("请先 /new 再删除旧会话")
            if self.approve("delete", {"id": sid}, "删除该会话及结果和检查点"):
                path = self.session.directory / (sid + ".json")
                folder = path.with_suffix("")
                if folder.exists():
                    if folder.resolve() != folder or folder.parent != self.session.directory:
                        raise ValueError("拒绝清理链接目录")
                    shutil.rmtree(folder)
                path.unlink()
        return "\n".join(f"{sid} {p} {title} {'未完成' if pending else ''}"
                         for sid, p, title, pending in self.session.listing()) or "暂无历史"

    def cmd_permissions(self, args):
        action, _, command = args.partition(" ")
        rules = self.registry.sessions
        if action == "allow":
            self.require_default()
            if decide_bash_permission(command, self.cfg.rules).effect == "deny":
                raise ValueError("禁止覆盖危险命令或拒绝规则")
            if self.approve("session", {"bash": command}, "本会话内重复允许完全相同的命令"):
                rules.add(command)
        elif action == "revoke":
            rules.discard(command)
        elif action == "clear":
            rules.clear()
        return f"{self.mode.mode.value} 固定规则 {self.cfg.rules} 临时允许 {sorted(rules)}"

    def require_default(self):
        if self.mode.mode is AgentMode.PLAN:
            raise ValueError("规划模式不允许此操作")

    def cmd_mcp(self, args):
        action, _, name = args.partition(" ")
        if action in {"enable", "reconnect"}:
            self.require_default()
            self.registry.visible_mcp = None
            return self.services.start(name)
        if action == "find":
            self.require_default()
            return self.find_mcp({"query": name}).content
        if action == "disable":
            self.services.stop(name)
        return self.services.status()

    def cmd_agents(self, args):
        if args == "close":
            self.team.close()
            return "已关闭团队，/new 可重新建立"
        if args:
            return self.team.member(*args.split(maxsplit=2))
        return str(self.team.members)

    def cmd_tasks(self, args):
        action, _, rest = args.partition(" ")
        team = self.team
        if action == "cancel":
            team.cancel(rest or "all")
        elif action == "show":
            return team.summary(rest or "all")
        elif action:
            self.require_default()
            if action in {"run", "add"}:
                who, deps, goal = rest.split(maxsplit=2)
                member, _, tree = who.partition(":")
                key = team.submit(goal, "" if member == "-" else member,
                                  () if deps == "-" else deps.split(","), tree)
                if action == "run":
                    return team.wait(key, self.token, self.approve)
            elif action == "claim":
                team.claim(*rest.split())
            elif action == "send":
                return team.send(*rest.split(maxsplit=1))
            elif action == "review":
                team.review(self.approve)
            elif action == "wait":
                return team.wait(rest, self.token, self.approve)
            else:
                raise ValueError(HELP["tasks"])
        return team.summary()

    def cmd_changes(self, args):
        if args == "diff":
            return git(self.cfg.root, "diff", "--no-ext-diff", "--no-textconv", "HEAD") or "没有跟踪差异"
        rows = [r["diff"] for r in self.registry.changes.records]
        return "\n".join(rows) + "\n" + git(self.cfg.root, "status", "--short", check=False)

    def cmd_undo(self, args):
        self.require_default()
        changes = self.registry.changes
        if changes.records and self.approve("undo", {"path": changes.records[-1]["path"]}, "撤销最近一次修改"):
            return changes.undo()
        return "未撤销"

    def cmd_worktree(self, args):
        action, _, name = args.partition(" ")
        if action and action not in {"list", "diff"}:
            self.require_default()
            if any(t.tree == name and t.status in {"waiting", "running"} for t in self.team.tasks.values()):
                raise ValueError("任务仍在使用工作树")
            if not self.approve("worktree", {"action": action, "name": name}, "修改 Git 工作树或快进集成"):
                return "未执行"
        return self.trees.run(action or "list", name)
