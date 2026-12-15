"""有限的单层子任务与共享任务板。所有可交互审批由主线程消费。"""

import re
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from queue import Empty, Queue
from threading import RLock

from mecode.core.cancellation import AgentCancelled
from mecode.security import redact

from .worker import Task, Worker


class Team:
    """依赖完成才提交任务，避免线程池被等待依赖的工作占满。"""

    def __init__(self, cfg, adapter, trees, hooks, folder):
        self.cfg, self.trees, self.hooks = cfg, trees, hooks
        self.worker = Worker(cfg, folder, adapter, hooks.emit, self.send, self.reserve)
        self.members = {"reader": "只读分析代码，说明依据和不确定性。"}
        self.tasks: dict[str, Task] = {}
        self.pool = ThreadPoolExecutor(cfg.workers, thread_name_prefix="MeCode-agent")
        self.lock = RLock()
        self.approvals = Queue()
        self.closed = False
        self.requests = self.tokens = 0

    def has_active(self, *, tree: str | None = None) -> bool:
        """有任务未结束时阻止更换模型或操作其工作树。"""
        with self.lock:
            return any(t.active and (tree is None or t.tree == tree) for t in self.tasks.values())

    def reserve(self, count: int) -> None:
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
                if any(t.member == name and t.active for t in self.tasks.values()):
                    raise ValueError("该成员仍有任务")
                del self.members[name]
            else:
                raise ValueError("成员参数错误")
        return str(self.members)

    def submit(self, goal, member="reader", dependencies=(), tree=""):
        with self.lock:
            if self.closed or len(self.tasks) >= 32 or not goal.strip():
                raise ValueError("团队已关闭、任务过多或目标为空")
            if (
                member
                and member not in self.members
                or any(d not in self.tasks for d in dependencies)
            ):
                raise ValueError("成员或前置任务不存在")
            if tree:
                self.trees.checked(tree)
                if self.has_active(tree=tree):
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
                return answer.result(timeout=0.05)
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
                    name, args, f"子任务 {task.key} 工作树 {task.tree} {reason}"
                )
            except BaseException:
                answer.set_result(False)
                raise
            answer.set_result(allowed is True)

    def send(self, key, message, sender="用户"):
        with self.lock:
            task = self.tasks[key]
            if not task.active or task.inbox.qsize() >= 20:
                raise ValueError("收件任务已结束或收件箱已满")
            task.inbox.put(f"{sender} {redact(message)[:1000]}")
        return "消息已入队"

    def _run(self, task: Task) -> None:
        """只在领取依赖结果和提交完成状态时持锁，网络与审批期间允许取消。"""
        status, result = "failed", ""
        try:
            task.token.raise_if_cancelled()
            self.hooks.emit("SubAgentStart", task.member, task.token, goal=task.goal)
            root = self.trees.checked(task.tree) if task.tree else self.cfg.root
            with self.lock:
                role = self.members[task.member]
                dependencies = {key: self.tasks[key].result for key in task.dependencies}
            status, result = self.worker.run(
                task, root, role, dependencies, partial(self._approval, task)
            )
        except AgentCancelled:
            status = "cancelled"
        except Exception as exc:
            result = f"任务失败 {type(exc).__name__} {redact(str(exc))[:300]}"
        finally:
            try:
                self.hooks.emit("SubAgentStop", task.member, task.token, status=status)
            except AgentCancelled:
                status = "cancelled"
            except Exception as exc:
                # 后置事件失败不能让 wait 永久阻塞，也不能抹掉已获得的结果。
                result += f"\n结束事件失败 {type(exc).__name__}"
            finally:
                with self.lock:
                    task.status = "cancelled" if task.token.is_cancelled else status
                    task.result = redact(result)[-8000:]
                    self._schedule()

    def wait(self, key, token, approve):
        task = self.tasks[key]
        try:
            while task.active:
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
                token.wait(0.05)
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
            rows = [
                f"团队 {self.requests}/{self.cfg.requests} 请求，预留 {self.tokens}/{self.cfg.tokens} tokens，"
                f"待审批 {self.approvals.qsize()}"
            ]
            for t in self.tasks.values() if key == "all" else [self.tasks[key]]:
                rows.append(f"{t.key} {t.member} {t.tree} {t.status} {t.goal[:80]}\n{t.result}")
            return "\n".join(rows)

    def close(self):
        with self.lock:
            self.closed = True
            self.cancel()
        self.pool.shutdown(wait=True)
