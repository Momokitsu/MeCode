"""按需连接模型，并在主会话和子任务间复用适配器。"""

import os
from threading import Lock

from mecode.settings import Settings

from .adapters import AnthropicAdapter, OpenAIAdapter
from .client import OpenAIClient, create_client


class ModelConnection:
    """首次真正请求时再初始化 SDK，纯本地命令无需密钥。"""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.adapter = None
        self.lock = Lock()

    def connect(self) -> OpenAIAdapter | AnthropicAdapter:
        with self.lock:
            if self.adapter is None:
                client = create_client(os.getenv("DEEPSEEK_API_KEY"), self.cfg.protocol, self.cfg)
                self.adapter = (
                    OpenAIAdapter(client)
                    if isinstance(client, OpenAIClient)
                    else AnthropicAdapter(client)
                )
            return self.adapter

    def stream_response(self, *args, **kwargs):
        return self.connect().stream_response(*args, **kwargs)

    def build_result_messages(self, executions):
        return self.connect().build_result_messages(executions)

    def close(self) -> None:
        if self.adapter:
            sdk = getattr(self.adapter.client, "client", None)
            if sdk:
                sdk.close()
            self.adapter = None
