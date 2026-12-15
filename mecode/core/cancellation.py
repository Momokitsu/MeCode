"""一轮 Agent 执行使用的取消信号。"""

from threading import Event


class AgentCancelled(Exception):
    """当前轮请求取消，由 Agent 内部处理。"""


class CancellationToken:
    def __init__(self) -> None:
        self._event = Event()

    def cancel(self) -> None:
        """发出取消请求；重复调用也安全。"""
        self._event.set()

    def wait(self, seconds: float) -> bool:
        """退避和等待子任务期间也能立即观察取消。"""
        return self._event.wait(seconds)

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        """在检查点把取消标记转换为控制流异常。"""
        if self.is_cancelled:
            raise AgentCancelled()
