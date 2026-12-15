"""管理消息历史，生成发给 API 的消息列表"""

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class Conversation:
    def __init__(self):
        self._history: list[dict] = []

    @property
    def user_prompts(self) -> list[str]:
        """只返回普通用户问题，排除历史摘要和 Anthropic 工具结果。"""
        return [
            m["content"]
            for m in self._history
            if m["role"] == "user"
            and isinstance(m["content"], str)
            and not m["content"].startswith("[历史摘要]")
        ]

    def messages_for(self, user_text: str) -> list[dict]:
        """
        把已有问答和新问题组合成一份请求列表
        """
        # 工具调用含有嵌套列表，请求里的改动不能影响已保存的历史。
        messages = deepcopy(self._history)
        messages.append({"role": "user", "content": user_text})
        return messages

    def replace_history(self, messages: list[dict]) -> None:
        """提交由 messages_for 生成的独立副本，要求所有工具结果已配对。"""
        self._history = messages


@dataclass
class TextDelta:
    text: str


@dataclass
class StreamEnd:
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_content: str = ""
    # 保存 SDK 的原始结束原因
    stop_reason: str | None = None
    cache_hit_tokens: int | None = None
    cache_miss_tokens: int | None = None


@dataclass
class ToolResult:
    content: str  # 返回给模型的文本内容
    is_error: bool = False  # 标记为错误结果

    error_kind: (
        Literal[
            "unknown_tool",
            "mode_denied",
            "permission_denied",
            "invalid_arguments",
            "tool_unavailable",
            "mcp_tool_error",
            "mcp_protocol_error",
            "mcp_connection_error",
            "mcp_timeout",
            "unsupported_content",
            "cancelled",
        ]
        | None
    ) = None


@dataclass
class ToolCall:
    name: str
    arguments_json: str
    call_id: str


@dataclass
class ToolExecuted:
    call: ToolCall  # 事件
    result: ToolResult  # 结果


@dataclass
class LLMResponse:
    # 可直接放入下一次请求的助手消息，包含协议要求的思考内容。
    assistant_message: dict
    tool_calls: list[ToolCall]  # 来自完整回复的工具调用


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0
    cache_hit_tokens: int | None = 0
    cache_miss_tokens: int | None = 0


@dataclass(frozen=True)
class UsageReport:
    total: TokenUsage  # 能确认的整轮总数；对应项有缺失时为 None。
    received: TokenUsage  # 已经收到的各请求统计快照之和
    partial: bool  # 是否 统计缺失或尚未取得最终统计


@dataclass
class UsageAccumulator:
    _total: TokenUsage = field(default_factory=TokenUsage)  # 保证每个统计器拥有独立的统计对象
    _received: TokenUsage = field(default_factory=lambda: TokenUsage(None, None, None, None))
    _partial: bool = False

    def add(self, usage: TokenUsage, *, final: bool) -> UsageReport:
        """登记一个请求的最终可用统计，每个请求只登记一次。"""

        def add_total(old: int | None, current: int | None) -> int | None:
            if not final or old is None or current is None:
                return None
            return old + current

        def add_received(old: int | None, current: int | None) -> int | None:
            if current is None:
                return old
            if old is None:
                return current
            return old + current

        # 分别累计输入、输出。
        self._total = TokenUsage(
            prompt_tokens=add_total(self._total.prompt_tokens, usage.prompt_tokens),
            completion_tokens=add_total(self._total.completion_tokens, usage.completion_tokens),
            cache_hit_tokens=add_total(self._total.cache_hit_tokens, usage.cache_hit_tokens),
            cache_miss_tokens=add_total(self._total.cache_miss_tokens, usage.cache_miss_tokens),
        )

        self._received = TokenUsage(
            prompt_tokens=add_received(self._received.prompt_tokens, usage.prompt_tokens),
            completion_tokens=add_received(
                self._received.completion_tokens, usage.completion_tokens
            ),
            cache_hit_tokens=add_received(self._received.cache_hit_tokens, usage.cache_hit_tokens),
            cache_miss_tokens=add_received(
                self._received.cache_miss_tokens, usage.cache_miss_tokens
            ),
        )

        missing = any(
            value is None
            for value in (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.cache_hit_tokens,
                usage.cache_miss_tokens,
            )
        )
        self._partial = self._partial or not final or missing

        return self.snapshot()

    def snapshot(self) -> UsageReport:
        """取得当前累计用量，不改变累计状态。"""
        return UsageReport(total=self._total, received=self._received, partial=self._partial)


@dataclass
class RequestUsageTracker:
    # 使用 default_factory，四个字段初始均为 None。
    usage: TokenUsage = field(default_factory=lambda: TokenUsage(None, None, None, None))
    final_received: bool = False

    def observe(
        self,
        usage: TokenUsage,
        *,
        final: bool = False,
    ) -> None:
        """合并本请求的最新统计，非空字段覆盖旧值，不相加。"""
        old = self.usage

        self.usage = TokenUsage(
            prompt_tokens=(
                usage.prompt_tokens if usage.prompt_tokens is not None else old.prompt_tokens
            ),
            completion_tokens=(
                usage.completion_tokens
                if usage.completion_tokens is not None
                else old.completion_tokens
            ),
            cache_hit_tokens=(
                usage.cache_hit_tokens
                if usage.cache_hit_tokens is not None
                else old.cache_hit_tokens
            ),
            cache_miss_tokens=(
                usage.cache_miss_tokens
                if usage.cache_miss_tokens is not None
                else old.cache_miss_tokens
            ),
        )

        self.final_received = self.final_received or final

    def snapshot(self) -> TokenUsage:
        """取得当前不可变统计快照。"""
        return self.usage


@dataclass
class IterationStarted:
    iteration: int
    max_iterations: int


@dataclass
class ToolStarted:
    call: ToolCall


@dataclass
class UsageUpdated:
    usage: UsageReport


@dataclass
class LoopComplete:
    iterations: int
    reason: Literal["completed", "max_iterations", "unknown_tool_limit", "cancelled"]
    usage: UsageReport


AgentEvent = TextDelta | IterationStarted | ToolStarted | ToolExecuted | UsageUpdated | LoopComplete


@dataclass
class ToolBatch:
    concurrent: bool
    calls: list[ToolCall]


@dataclass
class BatchExecutionResult:
    executions: list[ToolExecuted]  # 本批全部调用的结果，包含取消或未执行的结果。
    interrupted: bool = False  # 是否发生了 Ctrl+C
    error: Exception | None = None  # 调度器本身的异常


class AgentMode(str, Enum):
    DEFAULT = "default"
    PLAN = "plan"
