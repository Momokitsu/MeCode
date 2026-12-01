'''读取输入，调用客户端，显示回复'''

import os
import sys

from agent import AgentError, stream_agent_turn
from cancellation import CancellationToken
from config import BASH_PERMISSION_RULES, PROJECT_ROOT
from conversation import AgentMode, Conversation
from llm import LLMError, OpenAIClient, create_client
from permissions import validate_bash_rules
from prompts import ModeState, detect_session_environment, render_session_environment
from protocol_adapters import AnthropicAdapter, OpenAIAdapter
from terminal_ui import TerminalUI
from tools.registry import build_tools

EXIT_WORDS = {"/exit", "/quit", "/q"}


def main() -> int:
    try:
        validate_bash_rules(BASH_PERMISSION_RULES)
    except (TypeError, ValueError) as exc:
        print(f"Bash 权限规则配置错误: {exc}", file=sys.stderr)
        return 1

    try:
        protocol = os.environ.get("MECODE_PROTOCOL", "openai")
        client = create_client(os.environ.get("DEEPSEEK_API_KEY"), protocol=protocol)

        adapter = (
            OpenAIAdapter(client)
            if isinstance(client, OpenAIClient)
            else AnthropicAdapter(client)
        )

    except LLMError as exc:
        print(exc, file=sys.stderr)
        return 1

    conversation = Conversation()
    ui = TerminalUI(client.model)
    ui.show_banner()
    session_context = (
        render_session_environment(
            detect_session_environment(PROJECT_ROOT)
        ),
    )

    mode_state = ModeState()
    while True:
        try:
            user_input = ui.read_input().strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() in EXIT_WORDS:
            print("\n再见")
            break

        command = user_input.lower()
        if command == "/plan":
            if mode_state.set_mode(AgentMode.PLAN):
                ui.set_mode(mode_state.mode)
            continue
        if command == "/do":
            if mode_state.set_mode(AgentMode.DEFAULT):
                ui.set_mode(mode_state.mode)
            continue

        try:
            available_tools = build_tools(protocol, mode=mode_state.mode)
            cancel_token = CancellationToken()

            def request_approval(tool_name: str, arguments: dict[str, object], reason: str) -> bool:
                return ui.request_tool_approval(
                    tool_name, arguments, reason, cancel_token=cancel_token,
                )

            events = stream_agent_turn(
                adapter,
                conversation,
                user_input,
                tools=available_tools,
                session_context=session_context,
                cancel_token=cancel_token,
                mode_state=mode_state,
                request_approval=request_approval,
            )
            usage = ui.show_reply(user_input, events, cancel_token=cancel_token)
        except (LLMError, AgentError) as exc:
            print(flush=True)
            print(exc, file=sys.stderr)
            ui.show_usage(ui.last_usage, partial=isinstance(exc, LLMError))
            continue
        except KeyboardInterrupt as exc:
            print("\n本轮已中断，程序退出。")
            if str(exc):
                print(str(exc), file=sys.stderr)
            ui.show_usage(ui.last_usage, partial=True)
            break

        ui.show_usage(usage)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
