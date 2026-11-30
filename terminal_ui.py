"""MeCode 的启动标识、输入框和终端输出样式。"""

import os
import signal
import sys
from _thread import interrupt_main
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from threading import Event, Thread
from time import monotonic

from prompt_toolkit import Application, print_formatted_text
from prompt_toolkit.application import get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.input import create_input
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import FormattedTextControl, HSplit, Layout, Window
from prompt_toolkit.output import create_output
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Frame, TextArea
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.segment import Segment, Segments
from rich.text import Text

from cancellation import CancellationToken
from config import ESC_POLL_INTERVAL
from conversation import (
    AgentEvent,
    AgentMode,
    IterationStarted,
    LoopComplete,
    TextDelta,
    TokenUsage,
    ToolExecuted,
    ToolStarted,
    UsageUpdated,
    UsageAccumulator,
    UsageReport,
)


STYLE = Style.from_dict({
    "logo": "fg:#e6aa6d bold",
    "brand": "fg:#e6aa6d bold",
    "frame.border": "fg:#718391",
    "frame.label": "fg:#a6b8c4",
    "model": "fg:#83cdc1",
    "muted": "fg:#93a4b0",
    "prompt": "fg:#83cdc1 bold",
})

LOGO = (" /\\  /\\ ", "/  \\/  \\", "|      |")


class TerminalUI:
    def __init__(self, model: str) -> None:
        self.model = model
        # UI 只显示模式；是否允许执行工具仍由注册入口判断。
        self.mode = AgentMode.DEFAULT
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
        supports_prompt = os.name == "nt" or os.environ.get("TERM") != "dumb"
        # 重定向输入或输出时使用普通文本，便于管道和自动化测试读取。
        self._output = create_output() if interactive and supports_prompt else None
        self._console = Console() if self._output is not None else None
        # 请求失败时 show_reply 不会返回，入口仍可读取最近一次完整请求的累计用量。
        self.last_usage = UsageAccumulator().snapshot()

    def show_banner(self) -> None:
        if self._output is None:
            return

        columns = self._output.get_size().columns
        if columns < 28:
            self._print([("class:logo", "M  "), ("class:brand", "MeCode")])
            return

        width = min(columns - 1, 48)
        rule = "─" * (width - 2)
        self._print([("class:frame.border", f"╭{rule}╮")])
        for index, row in enumerate(LOGO):
            mark = f"  {row}   "
            name = "MeCode" if index == 1 else ""
            padding = " " * (width - 2 - len(mark) - len(name))
            self._print([
                ("class:frame.border", "│"),
                ("class:logo", mark),
                ("class:brand", name),
                ("class:frame.border", f"{padding}│"),
            ])
        self._print([("class:frame.border", f"╰{rule}╯")], end="\n\n")

    def read_input(self) -> str:
        mode_name = "规划" if self.mode is AgentMode.PLAN else "执行"
        if self._output is None:
            return input(f"user [{mode_name}]: ")

        def accept(buffer: Buffer) -> bool:
            get_app().exit(result=buffer.text)
            return False

        field = TextArea(
            height=1,
            multiline=False,
            wrap_lines=False,
            prompt=[("class:prompt", " › ")],
            accept_handler=accept,
        )
        status = Window(
            FormattedTextControl([
                ("class:muted", "  模型 "),
                ("class:model", self.model),
                ("class:muted", f"  ·  {mode_name}模式  ·  /plan 规划  /do 执行  /exit 退出"),
            ]),
            height=1,
            wrap_lines=False,
        )
        bindings = KeyBindings()

        @bindings.add("c-c")
        def interrupt(event: KeyPressEvent) -> None:
            event.app.exit(exception=KeyboardInterrupt())

        @bindings.add("c-d", filter=Condition(lambda: not field.text))
        def end_input(event: KeyPressEvent) -> None:
            event.app.exit(exception=EOFError())

        # 提交后收起输入框，让终端滚动区只留下对话内容。
        app: Application[str] = Application(
            layout=Layout(HSplit([Frame(field, title="输入"), status]), focused_element=field),
            key_bindings=bindings,
            erase_when_done=True,
            output=self._output,
            style=STYLE,
        )
        return app.run()

    def set_mode(self, mode: AgentMode) -> None:
        """入口切换模式后同步显示，不发起模型请求或修改历史。"""
        self.mode = AgentMode(mode)
        if self.mode is AgentMode.PLAN:
            self._show_status("已切换到规划模式：仅允许读取和搜索，计划输出到终端")
        else:
            self._show_status("已切换到执行模式：可使用全部工具")

    def show_reply(
        self,
        user_text: str,
        events: Iterator[AgentEvent],
        *,
        cancel_token: CancellationToken | None = None,
    ) -> tuple[str, UsageReport]:
        """显示循环事件，返回最终答复和累计用量；异常继续向调用方传播。"""
        self.begin_reply(user_text)
        # 每次请求重新收集正文，避免把中间操作说明拼进最终答复。
        parts: list[str] = []
        display_parts: list[str] = []
        answer = ""
        self.last_usage = UsageAccumulator().snapshot()
        live = None
        if self._console is not None:
            live = Live(
                console=self._console,
                auto_refresh=False,
                redirect_stdout=False,
                redirect_stderr=False,
                transient=True,
            )

        next_refresh = 0.0

        def flush_display() -> None:
            nonlocal next_refresh
            if live is not None:
                # 先固定工具调用前的正文，避免后续刷新把它画到工具结果下面。
                live.update(Text(""), refresh=True)
                live.stop()
                if display_parts:
                    self._console.print(Markdown("".join(display_parts), code_theme="monokai"))
            elif display_parts and not display_parts[-1].endswith("\n"):
                print(flush=True)
            display_parts.clear()
            next_refresh = 0.0

        with self._watch_cancel(cancel_token) as listening, (
            live if live is not None else nullcontext()
        ):
            try:
                if listening:
                    mode_name = "规划" if self.mode is AgentMode.PLAN else "执行"
                    self._show_status(f"运行中 · {mode_name}模式 · Esc 请求取消本轮 · Ctrl+C 退出")
                for event in events:
                    if isinstance(event, IterationStarted):
                        flush_display()
                        parts.clear()
                        self._show_status(f"第 {event.iteration}/{event.max_iterations} 次请求")
                        continue
                    if isinstance(event, UsageUpdated):
                        # 此处接收的已经是累计值，UI 不再相加。
                        self.last_usage = event.usage
                        continue
                    if isinstance(event, ToolStarted):
                        flush_display()
                        self._show_status(f"正在执行工具 {event.call.name}")
                        continue
                    if isinstance(event, ToolExecuted):
                        # 工具提示单独显示，正文只收集模型发来的文本片段。
                        flush_display()
                        self.show_tool_execution(event)
                        continue
                    if isinstance(event, LoopComplete):
                        self.last_usage = event.usage
                        flush_display()
                        if event.reason == "completed":
                            answer = "".join(parts)
                            self._show_status(f"本轮完成，共 {event.iterations} 次请求")
                        elif event.reason == "max_iterations":
                            self._show_status(f"已达到 {event.iterations} 次请求上限，本轮停止，任务可能尚未完成")
                        elif event.reason == "unknown_tool_limit":
                            # 阈值由 Agent 配置，UI 只解释停止原因，不在这里固定次数。
                            self._show_status("连续调用未知工具已达上限，本轮停止，任务可能尚未完成")
                        elif event.reason == "cancelled":
                            self._show_status("本轮已取消，可以继续输入新问题")
                        else:
                            self._show_status(f"本轮已停止，原因：{event.reason}")
                        # 继续消费到生成器结束，确保 Agent 的 finally 保存历史。
                        continue
                    if isinstance(event, TextDelta):
                        parts.append(event.text)
                        display_parts.append(event.text)
                        if live is None:
                            print(event.text, end="", flush=True)
                        else:
                            live.start(refresh=False)
                            if (now := monotonic()) >= next_refresh:
                                # 用累计的正文渲染，Markdown 标记可能跨越多个分片。
                                live.update(self._reply_preview("".join(display_parts)), refresh=True)
                                next_refresh = now + 0.08
            finally:
                try:
                    # UI 渲染出错时也显式关闭生成器，触发历史补齐与流资源释放。
                    close = getattr(events, "close", None)
                    if close is not None:
                        close()
                finally:
                    # 先移除有高度限制的预览，再将完整正文一次写入滚动区。
                    # 出错时也保留已收到的正文，便于用户查看中断位置。
                    flush_display()

        return answer, self.last_usage

    @contextmanager
    def _watch_cancel(self, cancel_token: CancellationToken | None) -> Iterator[bool]:
        """只在 Windows 交互终端的回复阶段监听键盘，离开后回收监听线程。"""
        if cancel_token is None or self._output is None or os.name != "nt":
            # 管道输入由 read_input 消费，不能让监听线程抢读。
            yield False
            return

        stopped = Event()
        # 运行阶段主动处理 Ctrl+C 按键，不依赖终端把它转换成系统信号。
        # interrupt_main 会在主线程触发此处理器，进入 Bash 清理和入口退出分支。
        previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with closing(create_input()) as keyboard, keyboard.raw_mode():
                def poll_keys() -> None:
                    while not stopped.is_set():
                        keys = keyboard.read_keys()
                        if not keys:
                            # 给 VT 序列一次补齐机会，再解析单独的 Esc。
                            if stopped.wait(ESC_POLL_INTERVAL):
                                break
                            keys = keyboard.read_keys() or keyboard.flush_keys()
                        for key in keys:
                            if stopped.is_set():
                                return
                            if key.key == Keys.ControlC:
                                # 在线程里直接 raise 只会结束监听线程；必须通知主线程。
                                interrupt_main()
                                return
                            if key.key == Keys.Escape:
                                # 线程只发信号，不操作生成器、SDK 流或 Rich 显示。
                                cancel_token.cancel()
                        # Esc 之后仍监听 Ctrl+C，网络等待时用户仍可请求退出。
                        stopped.wait(ESC_POLL_INTERVAL)

                listener = Thread(target=poll_keys, name="MeCode-Esc", daemon=True)
                listener.start()
                try:
                    yield True
                finally:
                    # 先回收线程，再恢复控制台模式和关闭输入对象，避免跨轮次抢读。
                    stopped.set()
                    listener.join()
        finally:
            signal.signal(signal.SIGINT, previous_handler)

    def _show_status(self, message: str) -> None:
        """进度提示独立显示，工具参数和结果仍由工具边框展示。"""
        if self._console is None:
            print(message, flush=True)
        else:
            self._console.print(Text(message, style="dim"))

    def _reply_preview(self, text: str) -> Segments:
        # 按终端实际宽度渲染后再限制行数，代码折行也计入预览高度。
        lines = self._console.render_lines(Markdown(text, code_theme="monokai"), pad=False)
        height = max(1, self._console.height - 2)
        segments: list[Segment] = []
        for line in lines[-height:]:
            if segments:
                segments.append(Segment.line())
            segments.extend(line)
        return Segments(segments)

    def begin_reply(self, user_text: str) -> None:
        if self._output is None:
            print("assistant:", flush=True)
            return
        self._print([("class:prompt", "› "), ("", user_text)], end="\n\n")
        self._print([("class:logo", "◆ "), ("class:brand", "MeCode")])

    def show_tool_execution(self, event: ToolExecuted) -> None:
        call = event.call
        result = event.result
        status = "失败" if result.is_error else "成功"
        title = f"工具 {call.name} · {status}"
        # 仅缩短终端预览，ToolResult 中的完整内容仍用于模型请求。
        lines = result.content.splitlines()
        preview = "\n".join(lines[:10])
        if len(lines) > 10:
            preview += f"\n其余 {len(lines) - 10} 行已省略"
        body = f"参数 {call.arguments_json}\n\n{preview}"
        if self._console is None:
            print(f"\n--- {title} ---\n{body}\n--- 工具结果结束 ---\n", flush=True)
        else:
            # Text 保留代码缩进和方括号，避免将文件内容作为 Markdown 或颜色标记解析。
            self._console.print()
            self._console.print(Panel(Text(body, tab_size=4), title=Text(title)))
            self._console.print()

    def show_usage(self, report: UsageReport, *, partial: bool = False) -> None:
        def format_count(total: int | None, received: int | None) -> str:
            if total is not None:
                return f"{total} tokens"
            if received is not None:
                return f"未知（已收到统计：{received} tokens）"
            return "未知"

        # 入口明确标记失败时，已完成请求的累计值也不能冒充整轮消耗。
        total = TokenUsage(None, None, None, None) if partial else report.total
        received = report.received
        usage = (
            f"输入: {format_count(total.prompt_tokens, received.prompt_tokens)}，"
            f"输出: {format_count(total.completion_tokens, received.completion_tokens)}\n"
            f"缓存命中: {format_count(total.cache_hit_tokens, received.cache_hit_tokens)}，"
            f"未命中: {format_count(total.cache_miss_tokens, received.cache_miss_tokens)}"
        )
        if partial or report.partial:
            # 失败请求可能没有返回统计，不把已完成请求的用量说成整轮总消耗。
            usage = f"用量统计不完整（可能不含失败或中断请求的全部消耗）\n{usage}"
        if self._output is None:
            print(f"\n{usage}")
            return
        self._print([("class:muted", f"\n  {usage}")], end="\n\n")

    def _print(self, fragments: list[tuple[str, str]], end: str = "\n") -> None:
        print_formatted_text(FormattedText(fragments), end=end, output=self._output, style=STYLE)
