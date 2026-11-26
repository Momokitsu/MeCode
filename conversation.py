'''管理消息历史，生成发给 API 的消息列表'''

from copy import deepcopy
from dataclasses import dataclass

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
        # 整轮成功后，将用户问题、助手消息和工具结果按原顺序一起存入历史。
        self._history.extend([{"role": "user", "content": user_text}, *deepcopy(reply_messages)])


@dataclass
class TextDelta:
    text: str


@dataclass
class StreamEnd:
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_content: str = ""


@dataclass
class ToolResult:
    content: str       # 返回给模型的文本内容
    is_error: bool = False # 标记为错误结果


@dataclass
class ToolCall:
    name: str
    arguments_json: str
    call_id: str


@dataclass
class ToolExecuted:
    call: ToolCall # 事件
    result: ToolResult # 结果