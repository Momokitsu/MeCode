"""有限的单层子任务与共享任务板。所有可交互审批由主线程消费。"""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import re
from threading import RLock
from queue import Empty, Queue

from agent import stream_agent_turn
from cancellation import CancellationToken, AgentCancelled
from changes import Changes
from conversation import TextDelta, LoopComplete, ToolResult
from prompts import ModeState, detect_session_environment, render_session_environment
from sessions import Session
from tools.registry import ToolRegistry, build_tools
from workspace import redact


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


class Team:
    """依赖完成才提交任务，避免线程池被等待依赖的工作占满。"""

    def __init__(self, cfg, adapter, trees, hooks, folder):
        self.cfg, self.adapter = cfg, adapter
        self.trees, self.hooks, self.folder = trees, hooks, folder
        self.members = {"reader": "只读分析代码，说明依据和不确定性。"}
        self.tasks: dict[str, Task] = {}
        self.pool = ThreadPoolExecutor(cfg.workers, thread_name_prefix="MeCode-agent")
        self.lock = RLock()
        self.approvals = Queue()
        self.closed = False
        self.requests = self.tokens = 0

    def reserve(self, count):
        """并发请求先预留估算输入和最大输出，避免多个成员同时耗尽额度。"""
        with self.lock:
            if self.requests >= self.cfg.requests or self.tokens + count > self.cfg.tokens:
                raise ValueError("团队请求或 Token 预算已用尽")
            self.requests += 1
            self.tokens += count

    def member(self, action, name, prompt=""):
        with self.lock:
            if action == "add" and re.fullmatch(r"[\w-]{1,40}", name) and prompt:
                if name in self.members or len(self.members) >= 16:
                    raise ValueError("成员重复或超过上限")
                self.members[name] = redact(prompt)[:1500]
            elif action == "remove" and name != "reader":
                if any(t.member == name and t.status in {"waiting", "running"} for t in self.tasks.values()):
                    raise ValueError("该成员仍有任务")
                del self.members[name]
            else:
                raise ValueError("成员参数错误")
        return str(self.members)

    def submit(self, goal, member="reader", dependencies=(), tree=""):
        with self.lock:
            if self.closed or len(self.tasks) >= 32 or not goal.strip():
                raise ValueError("团队已关闭、任务过多或目标为空")
            if member and member not in self.members or any(d not in self.tasks for d in dependencies):
                raise ValueError("成员或前置任务不存在")
            if tree:
                self.trees.checked(tree)
                if any(t.tree == tree and t.status in {"running", "waiting"} for t in self.tasks.values()):
                    raise ValueError("工作树已被占用")
            key = str(len(self.tasks) + 1)
            self.tasks[key] = Task(key, redact(goal)[:6000], member, tuple(dependencies), tree)
            self._schedule()
            return key

    def claim(self, key, member):
        with self.lock:
            task = self.tasks[key]
            if task.status != "waiting" or member not in self.members or task.member:
                raise ValueError("仅可认领未分配的任务")
            task.member = member
            self._schedule()

    def _schedule(self):
        # 所有依赖必须先存在，按插入顺序扫描就能传播失败，且无法形成环。
        for task in self.tasks.values():
            if task.status != "waiting":
                continue
            states = [self.tasks[d].status for d in task.dependencies]
            if self.closed or task.token.is_cancelled:
                task.status = "cancelled"
            elif any(s in {"failed", "blocked", "cancelled"} for s in states):
                task.status = "blocked"
            elif task.member and all(s == "done" for s in states):
                task.status = "running"
                task.future = self.pool.submit(self._run, task)

    def _approval(self, task, name, args, reason):
        answer = Future()
        self.approvals.put((task, name, args, reason, answer))
        while True:
            task.token.raise_if_cancelled()
            try:
                return answer.result(timeout=.05)
            except TimeoutError:
                continue

    def review(self, approve):
        while True:
            try:
                task, name, args, reason, answer = self.approvals.get_nowait()
            except Empty:
                break
            try:
                allowed = not task.token.is_cancelled and approve(
                    name, args, f"子任务 {task.key} 工作树 {task.tree} {reason}")
            except BaseException:
                answer.set_result(False)
                raise
            answer.set_result(allowed is True)

    def send(self, key, message, sender="用户"):
        with self.lock:
            task = self.tasks[key]
            if task.status not in {"waiting", "running"} or task.inbox.qsize() >= 20:
                raise ValueError("收件任务已结束或收件箱已满")
            task.inbox.put(f"{sender} {redact(message)[:1000]}")
        return "消息已入队"

    def _run(self, task):
        final, status = [], "failed"
        try:
            task.token.raise_if_cancelled()
            self.hooks.emit("SubAgentStart", task.member, task.token, goal=task.goal)
            root = self.trees.checked(task.tree) if task.tree else self.cfg.root
            allowed = {"read_file", "glob", "grep"}
            if task.tree:
                allowed.update({"write_file", "edit_file"})
            registry = ToolRegistry(root, allowed=allowed)
            session = Session(self.cfg)
            # 子任务使用独立存储，不覆盖主会话或参与 /resume last。
            session.path = self.folder / f"{task.key}-{session.sid}.json"
            registry.changes = Changes(root, session.folder)
            registry.limit = session.limit
            registry.hook = self.hooks.emit
            registry.worker_approval = lambda *args: self._approval(task, *args)

            def mail(args, **kwargs):
                if "to" in args:
                    return ToolResult(self.send(args["to"], args["message"], task.key))
                items = []
                while not task.inbox.empty():
                    items.append(task.inbox.get_nowait())
                return ToolResult("\n".join(items) or "暂无消息")

            registry.add("read_result", "读取子会话长结果",
                         {"id": {"type": "string"}, "offset": {"type": "integer"}}, ["id"],
                         lambda a, **kw: ToolResult(session.expand(a["id"], a.get("offset", 0))))
            registry.add("mail", "读取信箱。发送时提供 to 任务 ID 和 message。",
                         {"to": {"type": "string"}, "message": {"type": "string"}}, [], mail)
            goal = task.goal + "\n" + mail({}).content
            for key in task.dependencies:
                goal += f"\n前置任务 {key} 结果\n{self.tasks[key].result[:2000]}"
            events = stream_agent_turn(
                self.adapter, session, goal, registry=registry, mode_state=ModeState(),
                session_context=(render_session_environment(detect_session_environment(root)),),
                system_extra=f"\n你是成员 {task.member}，任务号 {task.key}。{self.members[task.member]}",
                tools=lambda: build_tools(self.cfg.protocol, registry=registry),
                cancel_token=task.token, request_approval=registry.worker_approval,
                max_iterations=min(self.cfg.requests, 10), reserve_request=self.reserve)
            for event in events:
                if isinstance(event, TextDelta):
                    final.append(event.text)
                elif isinstance(event, LoopComplete):
                    status = "done" if event.reason == "completed" else "failed"
                    if status == "failed":
                        final.append(event.reason)
        except AgentCancelled:
            status = "cancelled"
        except Exception as exc:
            final.append(f"任务失败 {type(exc).__name__} {redact(str(exc))[:300]}")
        finally:
            try:
                self.hooks.emit("SubAgentStop", task.member, task.token, status=status)
            except AgentCancelled:
                status = "cancelled"
            with self.lock:
                task.status = "cancelled" if task.token.is_cancelled else status
                task.result = redact("".join(final))[-8000:]
                self._schedule()

    def wait(self, key, token, approve):
        task = self.tasks[key]
        try:
            while task.status in {"waiting", "running"}:
                token.raise_if_cancelled()
                self.review(approve)
                pending = [task]
                seen = set()
                while pending:
                    item = pending.pop()
                    if item.key in seen:
                        continue
                    seen.add(item.key)
                    if not item.member and item.status == "waiting":
                        raise ValueError(f"任务 {item.key} 尚未分配")
                    pending.extend(self.tasks[d] for d in item.dependencies)
                token.wait(.05)
        except (AgentCancelled, KeyboardInterrupt):
            self.cancel(key)
            raise
        return self.summary(key)

    def cancel(self, key="all"):
        with self.lock:
            for task in self.tasks.values() if key == "all" else [self.tasks[key]]:
                task.token.cancel()
            self._schedule()

    def summary(self, key="all"):
        with self.lock:
            rows = [f"团队 {self.requests}/{self.cfg.requests} 请求，预留 {self.tokens}/{self.cfg.tokens} tokens，"
                    f"待审批 {self.approvals.qsize()}"]
            for t in self.tasks.values() if key == "all" else [self.tasks[key]]:
                rows.append(f"{t.key} {t.member} {t.tree} {t.status} {t.goal[:80]}\n{t.result}")
            return "\n".join(rows)

    def close(self):
        with self.lock:
            self.closed = True
            self.cancel()
        self.pool.shutdown(wait=True)
