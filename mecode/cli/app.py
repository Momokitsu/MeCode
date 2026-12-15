"""终端入口。按依赖顺序创建资源，由 ExitStack 逆序关闭。"""

import argparse
import subprocess
import sys
from contextlib import ExitStack

from mecode.cli.commands import execute
from mecode.cli.console import ConsoleSession
from mecode.cli.terminal import TerminalUI
from mecode.config import BASH_PERMISSION_RULES
from mecode.core.agent import AgentError, stream_agent_turn
from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.core.prompts import detect_session_environment, render_session_environment
from mecode.MCP.mcp_config import MCP_SERVER
from mecode.MCP.mcp_runtime import MCPRuntime, MCPRuntimeError
from mecode.MCP.services import Services
from mecode.models.client import LLMError
from mecode.models.connection import ModelConnection
from mecode.permissions import validate_bash_rules
from mecode.security import redact
from mecode.settings import Settings
from mecode.tools.registry import ToolRegistry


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
        cfg = Settings.read(
            opts.cwd, model=opts.model, protocol=opts.protocol, base_url=opts.base_url
        )
        ui = TerminalUI(cfg.model, interactive=opts.prompt is None)
        ui.root = cfg.root
        ui.show_banner()
        registry = ToolRegistry(cfg.root, rules=cfg.rules)
        with ExitStack() as stack:
            model = ModelConnection(cfg)
            stack.callback(model.close)
            services = Services(cfg, registry, ui, stack, MCPRuntime, MCP_SERVER)
            for name, server in services.configs.items():
                if server.enabled:
                    ui.show_mcp_status(services.start(name))
            return _chat(cfg, opts, ui, model, services, registry)
    except KeyboardInterrupt:
        return 0
    except (ValueError, TypeError, KeyError, OSError, MCPRuntimeError, LLMError) as exc:
        print(redact(str(exc)), file=sys.stderr)
        return 1


def _chat(cfg, opts, ui, model, services, registry) -> int:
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
                prompt = execute(app, line)
                if prompt:
                    app.hooks.emit("UserPromptSubmit", token=app.token, prompt=prompt)
                    requesting = True
                    events = stream_agent_turn(
                        model,
                        app.session,
                        prompt,
                        tools=app.definitions,
                        registry=registry,
                        session_context=(environment, app.memory.context(cfg.root), app.catalog()),
                        cancel_token=app.token,
                        mode_state=app.mode,
                        request_approval=app.approve,
                    )
                    try:
                        usage = ui.show_reply(prompt, events, cancel_token=app.token)
                    finally:
                        app.hooks.emit("Stop", token=app.token)
                    ui.show_usage(usage)
            except EOFError:
                return 0
            except AgentCancelled:
                ui.show_status("已取消")
            except (
                LLMError,
                AgentError,
                ValueError,
                OSError,
                TypeError,
                KeyError,
                subprocess.TimeoutExpired,
            ) as exc:
                print(redact(str(exc)), file=sys.stderr)
                if requesting:
                    ui.show_usage(ui.last_usage, partial=True)
                if opts.prompt is not None:
                    return 1
            if opts.prompt is not None:
                return 0
    finally:
        app.close()
