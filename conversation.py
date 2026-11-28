'''管理消息历史，生成发给 API 的消息列表'''

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal
from enum import Enum

class Conversation:
    def __init__(self):
        self._history: list[dict] = []

    def messages_for(self, user_text: str) -> list[dict]:
        '''
            把已有问答和新问题组合成一份请求列表
        '''
        # 工具调用含有嵌套列表，请求里的改动不能影响已保存的历史。
        messages = deepcopy(self._history)
        messages.append({"role": "user", "content": user_text})
        return messages

    def record_turn(self, user_text: str, assistant_text: str) -> None:
        '''
            收到有效回复后，调用该函数把这一问一答一起存入历史
        '''
        self.record_turn_messages(user_text, [{"role": "assistant", "content": assistant_text}])

    def record_turn_messages(self, user_text: str, reply_messages: list[dict]) -> None:
        # 保存本轮已配齐的完整消息，将用户问题、助手消息和工具结果按原顺序一起存入历史。
        self._history.extend([{"role": "user", "content": user_text}, *deepcopy(reply_messages)])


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


@dataclass
class ToolResult:
    content: str       # 返回给模型的文本内容
    is_error: bool = False # 标记为错误结果
    
    error_kind: Literal["unknown_tool",  "mode_denied"] | None = None # 供循环判断错误类别，不依赖错误文本。


@dataclass
class ToolCall:
    name: str
    arguments_json: str
    call_id: str


@dataclass
class ToolExecuted:
    call: ToolCall # 事件
    result: ToolResult # 结果


@dataclass
class LLMResponse:
    # 可直接放入下一次请求的助手消息，包含协议要求的思考内容。
    assistant_message: dict
    tool_calls: list[ToolCall] # 来自完整回复的工具调用
    stream_end: StreamEnd


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0


@dataclass
class UsageAccumulator:
    _total: TokenUsage = field(default_factory=TokenUsage) # 保证每个统计器拥有独立的统计对象

    def add(self, end: StreamEnd) -> TokenUsage:
        """累计一次请求的用量，返回新的累计快照。"""
        # 分别累计输入、输出。
        prompt_tokens = None
        completion_tokens = None
        if self._total.prompt_tokens is not None and end.prompt_tokens is not None:
            prompt_tokens = self._total.prompt_tokens + end.prompt_tokens
        if self._total.completion_tokens is not None and end.completion_tokens is not None:
            completion_tokens = self._total.completion_tokens + end.completion_tokens

        new_usage = TokenUsage(prompt_tokens, completion_tokens)

        self._total = new_usage
        return new_usage

    def snapshot(self) -> TokenUsage:
        """取得当前累计用量，不改变累计状态。"""
        return self._total


@dataclass
class IterationStarted:
    iteration: int
    max_iterations: int


@dataclass
class ToolStarted:
    call: ToolCall


@dataclass
class UsageUpdated:
    usage: TokenUsage


@dataclass
class LoopComplete:
    iterations: int
    reason: Literal["completed", "max_iterations", "unknown_tool_limit", "cancelled"]
    usage: TokenUsage


AgentEvent = (
    TextDelta
    | IterationStarted
    | ToolStarted
    | ToolExecuted
    | UsageUpdated
    | LoopComplete
)


@dataclass
class ToolBatch:
    concurrent: bool
    calls: list[ToolCall]


@dataclass
class BatchExecutionResult:
    executions: list[ToolExecuted] # 本批全部调用的结果，包含取消或未执行的结果。
    interrupted: bool = False # 是否发生了 Ctrl+C
    error: Exception | None = None # 调度器本身的异常


class AgentMode(str, Enum):
    DEFAULT = "default"
    PLAN = "plan"