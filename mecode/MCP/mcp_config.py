"""单个 stdio 或 HTTP Server 的配置；默认不启动外部进程。"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from mecode.config import MCP_CALL_TIMEOUT, MCP_CLOSE_TIMEOUT, MCP_STARTUP_TIMEOUT, PROJECT_ROOT


@dataclass(frozen=True)
class MCPServerConfig:
    server_id: str
    command: str = "http"
    args: tuple[str, ...] = ()
    cwd: Path = PROJECT_ROOT

    # 明确传给 Server 的普通环境变量。
    env: dict[str, str] = field(default_factory=dict, repr=False)

    # 从当前进程读取，并传给 Server 的环境变量名称。
    env_from_host: tuple[str, ...] = ()

    startup_timeout: float = MCP_STARTUP_TIMEOUT
    call_timeout: float = MCP_CALL_TIMEOUT
    close_timeout: float = MCP_CLOSE_TIMEOUT
    url: str = ""
    bearer_env: str = ""
    enabled: bool = False


MCP_SERVER: MCPServerConfig | None = None

# 演示服务只提供算术和等待工具。设置环境变量后，仍需在终端确认启动。
if os.environ.get("MECODE_MCP_DEMO") == "1":
    MCP_SERVER = MCPServerConfig(
        server_id="demo",
        command=sys.executable,
        args=("-B", "-u", str(Path(__file__).with_name("demo_server.py"))),
    )
