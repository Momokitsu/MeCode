"""单个子任务的独立会话、工具白名单和结果收集。"""

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue

from mecode.core.agent import stream_agent_turn
from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import LoopComplete, TextDelta, ToolResult
from mecode.core.prompts import ModeState, detect_session_environment, render_session_environment
from mecode.permissions import ApprovalCallback
from mecode.session.history import Session
from mecode.settings import Settings
from mecode.tools.changes import Changes
from mecode.tools.registry import ToolRegistry, build_tools


@dataclass
class Task:
    key: str
    goal: str
    member: str
    dependencies: tuple[str, ...]
    tree: str
    token: CancellationToken = field(default_factory=CancellationToken)
    status: str = "waiting"
    result: str = ""
    future: Future | None = None
    inbox: Queue = field(default_factory=Queue)

    @property
    def active(self) -> bool:
        return self.status in {"running", "waiting"}

    def receive(self) -> str:
        """读取当前已经到达的消息，不等待发送方。"""
        items = []
        while True:
            try:
                items.append(self.inbox.get_nowait())
            except Empty:
                return "\n".join(items) or "暂无消息"


@dataclass
class Worker:
    """调度器提供共享资源和回调。每次执行只创建当前任务的工具和历史。"""

    cfg: Settings
    folder: Path
    adapter: object
    hook: Callable
    send: Callable
    reserve: Callable[[int], None]

    def run(
        self,
        task: Task,
        root: Path,
        role: str,
        dependencies: dict[str, str],
        approve: ApprovalCallback,
    ) -> tuple[str, str]:
        allowed = {"read_file", "glob", "grep"}
        if task.tree:
            allowed.update({"write_file", "edit_file"})
        registry = ToolRegistry(root, allowed=allowed)
        session = Session(self.cfg, task_dir=self.folder / task.key)
        registry.changes = Changes(root, session.folder)
        registry.bind_results(session.results)
        registry.hook = self.hook
        registry.worker_approval = approve

        def mail(args, **kwargs):
            if "to" in args:
                if "message" not in args:
                    return ToolResult("发送消息需要 message", True, "invalid_arguments")
                return ToolResult(self.send(args["to"], args["message"], task.key))
            return ToolResult(task.receive())

        registry.add(
            "mail",
            "读取信箱。发送时提供 to 任务 ID 和 message。",
            {"to": {"type": "string"}, "message": {"type": "string"}},
            [],
            mail,
        )
        goal = task.goal + "\n" + task.receive()
        for key, result in dependencies.items():
            goal += f"\n前置任务 {key} 结果\n{result[:2000]}"
        events = stream_agent_turn(
            self.adapter,
            session,
            goal,
            registry=registry,
            mode_state=ModeState(),
            session_context=(render_session_environment(detect_session_environment(root)),),
            system_extra=f"\n你是成员 {task.member}，任务号 {task.key}。{role}",
            tools=lambda: build_tools(self.cfg.protocol, registry=registry),
            cancel_token=task.token,
            request_approval=approve,
            max_iterations=min(self.cfg.requests, 10),
            reserve_request=self.reserve,
        )
        status = "failed"
        final = []
        for event in events:
            if isinstance(event, TextDelta):
                final.append(event.text)
            elif isinstance(event, LoopComplete):
                if event.reason == "completed":
                    status = "done"
                elif event.reason == "cancelled":
                    status = "cancelled"
                else:
                    final.append(event.reason)
        return status, "".join(final)
