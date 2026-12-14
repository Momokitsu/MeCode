"""终端入口。按依赖顺序创建资源，由 ExitStack 逆序关闭。"""

import argparse
import os
import sys
import subprocess
from contextlib import ExitStack
from threading import Lock

from agent import AgentError, stream_agent_turn
from cancellation import AgentCancelled, CancellationToken
from commands import ConsoleSession
from config import BASH_PERMISSION_RULES
from llm import LLMError, OpenAIClient, create_client
from permissions import validate_bash_rules
from prompts import detect_session_environment, render_session_environment
from protocol_adapters import AnthropicAdapter, OpenAIAdapter
from terminal_ui import TerminalUI
from tools.registry import ToolRegistry
from MCP.mcp_config import MCP_SERVER
from MCP.mcp_runtime import MCPRuntime, MCPRuntimeError
from MCP.services import Services
from workspace import Settings, redact


class ModelConnection:
    """首次真正请求时再初始化 SDK，纯本地命令无需密钥。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.adapter = None
        self.lock = Lock()

    def connect(self):
        with self.lock:
            if self.adapter is None:
                client = create_client(os.getenv("DEEPSEEK_API_KEY"), self.cfg.protocol, self.cfg)
                self.adapter = OpenAIAdapter(client) if isinstance(client, OpenAIClient) else AnthropicAdapter(client)
            return self.adapter

    def stream_response(self, *args, **kwargs):
        return self.connect().stream_response(*args, **kwargs)

    def build_result_messages(self, executions):
        return self.connect().build_result_messages(executions)

    def close(self):
        if self.adapter:
            sdk = getattr(self.adapter.client, "client", None)
            if sdk:
                sdk.close()
            self.adapter = None


def cli():
    """命令行入口，保留 main(argv) 供嵌入和测试。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    return main(sys.argv[1:])


def main(argv=()) -> int:
    parser = argparse.ArgumentParser(prog="mecode")
    parser.add_argument("-C", "--cwd", default=".")
    parser.add_argument("--model")
    parser.add_argument("--protocol", choices=["openai", "anthropic"])
    parser.add_argument("--base-url")
    parser.add_argument("--resume", nargs="?", const="last")
    parser.add_argument("-p", "--print", dest="prompt", help="非交互单次输入")
    opts = parser.parse_args(argv)
    try:
        validate_bash_rules(BASH_PERMISSION_RULES)
        cfg = Settings.read(opts.cwd, model=opts.model, protocol=opts.protocol, base_url=opts.base_url)
        ui = TerminalUI(cfg.model)
        ui.root = cfg.root
        if opts.prompt is not None:
            ui._output = ui._console = None
        ui.show_banner()
        registry = ToolRegistry(cfg.root, rules=cfg.rules)
        with ExitStack() as stack:
            model = ModelConnection(cfg)
            stack.callback(model.close)
            services = Services(cfg, registry, ui, stack, MCPRuntime, MCP_SERVER)
            for name, server in services.configs.items():
                if server.enabled:
                    ui.show_mcp_status(services.start(name))
            result = _chat(cfg, opts, ui, model, services, registry)
            return result if type(result) is int else 0
    except KeyboardInterrupt:
        return 0
    except (ValueError, TypeError, KeyError, OSError, MCPRuntimeError, LLMError) as exc:
        print(redact(str(exc)), file=sys.stderr)
        return 1


def _chat(cfg, opts, ui, model, services, registry):
    app = ConsoleSession(cfg, ui, model, registry, services, opts.resume)
    try:
        environment = render_session_environment(detect_session_environment(cfg.root))
        while True:
            app.token = CancellationToken()
            requesting = False
            try:
                try:
                    context = app.context()
                except (OSError, ValueError, TypeError):
                    context = "上下文不可读，请检查配置与记忆"
                ui.status = f"{context} · 任务 {len(app.team.tasks)} · MCP {len(services.active)}"
                line = (opts.prompt if opts.prompt is not None else ui.read_input()).strip()
                if line.startswith(("/tasks run ", "/tasks wait ")):
                    with ui._watch_cancel(app.token):
                        prompt = app.execute(line)
                else:
                    prompt = app.execute(line)
                if prompt:
                    app.hooks.emit("UserPromptSubmit", token=app.token, prompt=prompt)
                    requesting = True
                    events = stream_agent_turn(
                        model, app.session, prompt, tools=app.definitions, registry=registry,
                        session_context=(environment, app.memory.context(cfg.root), app.catalog()),
                        cancel_token=app.token, mode_state=app.mode, request_approval=app.approve,
                    )
                    try:
                        usage = ui.show_reply(prompt, events, cancel_token=app.token)
                    finally:
                        app.hooks.emit("Stop", token=app.token)
                    ui.show_usage(usage)
            except EOFError:
                return 0
            except AgentCancelled:
                ui._show_status("已取消")
            except (LLMError, AgentError, ValueError, OSError, TypeError, KeyError,
                    subprocess.TimeoutExpired) as exc:
                print(redact(str(exc)), file=sys.stderr)
                if requesting:
                    ui.show_usage(ui.last_usage, partial=True)
                if opts.prompt is not None:
                    return 1
            if opts.prompt is not None:
                return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(cli())
