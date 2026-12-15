"""管理多台独立服务器，显式连接和恢复，不重发任何历史调用。"""

import re
from dataclasses import replace
from pathlib import Path

from mecode.core.cancellation import AgentCancelled, CancellationToken

from .mcp_config import MCPServerConfig
from .mcp_runtime import MCPRuntimeError
from .mcp_tools import adapt_tools


class Services:
    def __init__(self, cfg, registry, ui, stack, factory, demo=None):
        self.registry, self.ui, self.stack = registry, ui, stack
        self.factory = factory
        self.configs = {}
        self.active = {}
        if demo:
            self.configs[demo.server_id] = replace(demo, cwd=cfg.root, enabled=True)
        for name, raw in cfg.servers.items():
            if not re.fullmatch(r"[\w-]{1,50}", name) or name in self.configs:
                raise ValueError("服务名无效或重复")
            options = raw.copy()
            if bool(options.get("command")) == bool(options.get("url")):
                raise ValueError("每台 MCP 服务需指定 command 或 url 之一")
            for key in ("args", "env_from_host"):
                if key in options:
                    if type(options[key]) is not list:
                        raise ValueError("MCP 参数必须为列表")
                    options[key] = tuple(options[key])
            cwd = (cfg.root / Path(options.pop("cwd", "."))).resolve()
            config = MCPServerConfig(name, cwd=cwd, **options)
            if type(config.enabled) is not bool:
                raise ValueError("enabled 必须是布尔值")
            self.configs[name] = config

    def stop(self, name):
        runtime = self.active.pop(name, None)
        self.registry.unregister(name)
        if runtime:
            runtime.close()

    def start(self, name):
        config = self.configs[name]
        self.stop(name)
        token = CancellationToken()
        runtime = None
        try:
            runtime = self.factory(config)
            self.stack.callback(runtime.close)
            if self.ui.request_mcp_start(config, cancel_token=token) is not True:
                runtime.close()
                return "跳过启动"
            with self.ui.watch_mcp_start(token):
                definitions = runtime.start(cancel_token=token)
                tools, skipped = adapt_tools(runtime, definitions)
            token.raise_if_cancelled()
            self.registry.register_mcp(tools)
            for reason in skipped:
                self.ui.show_mcp_status(reason)
            if tools:
                self.active[name] = runtime
            else:
                runtime.close()
            return f"{name} 已注册 {len(tools)} 个工具"
        except (AgentCancelled, ValueError, TypeError, OSError, MCPRuntimeError) as exc:
            if runtime:
                runtime.close()
            if isinstance(exc, MCPRuntimeError) and exc.phase == "close":
                raise
            return f"{name} 启动取消或失败（{type(exc).__name__}）"

    def status(self):
        rows = []
        for name in self.configs:
            runtime = self.active.get(name)
            state = "未连接" if not runtime else ("已连接" if runtime.is_available else "已断开")
            rows.append(f"{name} {state}")
        return "\n".join(rows) or "未配置 MCP"
