"""绑定终端会话、工作区和工具，统一处理会话切换与资源回收。"""

from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import AgentMode, ToolResult
from mecode.core.prompts import ModeState, build_stable_system_prompt
from mecode.extensions.hooks import Hooks
from mecode.extensions.memory import Memory
from mecode.extensions.skills import discover
from mecode.session.context import estimate
from mecode.session.history import Session
from mecode.team.scheduler import Team
from mecode.team.worktrees import Worktrees
from mecode.tools.changes import Changes
from mecode.tools.registry import build_tools

from .commands import ALIASES, COMMANDS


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
        self.hooks = Hooks(cfg, self.approve, ui.show_status)
        self.team = None
        self.ui.commands = ["/" + name for name in (*COMMANDS, *ALIASES)]
        self.switch(resume)
        self._register()

    def switch(self, sid=None):
        session = Session(self.cfg, sid)
        changes = Changes(self.cfg.root, session.folder)
        if self.team:
            self.close()
        self.session = session
        self.ui.reset_history()
        self.registry.allowed_bash_commands.clear()
        self.registry.visible_mcp = None
        self.registry.changes = changes
        self.registry.bind_results(session.results)
        self.registry.hook = self.hooks.emit
        session.precompact = lambda token: self.hooks.emit("PreCompact", token=token)
        self.team = Team(self.cfg, self.adapter, self.trees, self.hooks, session.folder / "agents")
        self.hooks.emit("SessionStart", session.sid)
        if session.interrupted:
            self.ui.show_status("已恢复异常退出检查点，请核对副作用，未自动重试")
        return f"会话 {session.sid} {session.title}"

    def close(self):
        self.team.close()
        self.hooks.emit("SessionEnd", self.session.sid)

    def approve(self, name, args, reason):
        return self.ui.request_tool_approval(
            name, args, reason, cancel_token=self.token, **self.registry.approval_details(name)
        )

    def _register(self):
        string = {"type": "string"}
        add = self.registry.add
        if self.skills:
            add(
                "load_skill",
                "按名称加载技能或所属资源文件",
                {"name": string, "arguments": string, "resource": string},
                ["name"],
                lambda a, **kw: ToolResult(
                    self.skills[a["name"]].load(a.get("arguments", ""), a.get("resource", ""))
                ),
            )
        add(
            "find_mcp",
            "按关键词筛选外部工具，下一次请求提供最多 12 个匹配定义。",
            {"query": string},
            ["query"],
            self.find_mcp,
        )
        add(
            "delegate",
            "分配子任务。默认只读，指定已有工作树可申请编辑。默认同步。",
            {
                "goal": string,
                "member": string,
                "tree": string,
                "background": {"type": "boolean"},
                "dependencies": {"type": "array", "items": string},
            },
            ["goal"],
            self.delegate,
            ask=True,
        )
        add(
            "task_status",
            "查看子任务结果及成员",
            {"id": string},
            [],
            lambda a, **kw: ToolResult(
                str(self.team.members) + "\n" + self.team.summary(a.get("id", "all"))
            ),
        )

    def find_mcp(self, args, **kwargs):
        query = args["query"].casefold()
        matches = [
            name
            for name, tool in self.registry.tools.items()
            if tool.get("source") == "mcp"
            and tool["is_available"]()
            and query in (name + " " + tool["description"]).casefold()
        ]
        self.registry.visible_mcp = set(matches[:12])
        return ToolResult(f"共 {len(matches)} 项，已加载 {matches[:12]}")

    def delegate(self, args, *, cancel_token):
        key = self.team.submit(
            args["goal"],
            args.get("member", "reader"),
            args.get("dependencies", ()),
            args.get("tree", ""),
        )
        if args.get("background"):
            return ToolResult(f"已安排后台任务 {key}")
        return ToolResult(self.team.wait(key, cancel_token, self.approve))

    def catalog(self):
        return "\n".join(f"{s.name} ({s.scope}) {s.description}" for s in self.skills.values())[
            :2500
        ]

    def definitions(self):
        external = [
            t
            for t in self.registry.tools.values()
            if t.get("source") == "mcp" and t["is_available"]()
        ]
        if self.registry.visible_mcp is None and (
            len(external) > 12
            or estimate([(t["description"], t["input_schema"]) for t in external])
            > self.cfg.window // 4
        ):
            self.registry.visible_mcp = set()
        return build_tools(self.cfg.protocol, mode=self.mode.mode, registry=self.registry)

    def context(self):
        used = (
            self.session.history_tokens
            + estimate(self.definitions())
            + estimate(
                [build_stable_system_prompt(), self.memory.context(self.cfg.root), self.catalog()]
            )
        )
        return f"上下文约 {used}/{self.cfg.window}，预留输出 {self.cfg.reserve}"

    def require_default(self) -> None:
        if self.mode.mode is AgentMode.PLAN:
            raise ValueError("规划模式不允许此操作")

    def set_mode(self, mode: AgentMode) -> None:
        if self.mode.set_mode(mode):
            self.hooks.plan = mode == AgentMode.PLAN
            if self.hooks.plan:
                self.team.cancel()
            self.ui.set_mode(mode)
