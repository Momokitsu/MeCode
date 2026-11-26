"""MeCode 的启动标识、输入框和终端输出样式。"""

import os
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from time import monotonic

from prompt_toolkit import Application, print_formatted_text
from prompt_toolkit.application import get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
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

from conversation import StreamEnd, TextDelta, ToolExecuted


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
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
        supports_prompt = os.name == "nt" or os.environ.get("TERM") != "dumb"
        # 重定向输入或输出时使用普通文本，便于管道和自动化测试读取。
        self._output = create_output() if interactive and supports_prompt else None
        self._console = Console() if self._output is not None else None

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
        if self._output is None:
            return input("user: ")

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
                ("class:muted", "  ·  /exit 退出"),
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

    def show_reply(
        self, user_text: str, events: Iterator[TextDelta | ToolExecuted | StreamEnd]
    ) -> tuple[str, StreamEnd]:
        self.begin_reply(user_text)
        parts: list[str] = []
        display_parts: list[str] = []
        usage = StreamEnd(prompt_tokens=None, completion_tokens=None)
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
        with live if live is not None else nullcontext():
            try:
                for event in events:
                    if isinstance(event, StreamEnd):
                        usage = event
                        continue
                    if isinstance(event, ToolExecuted):
                        # 工具提示单独显示，正文只收集模型发来的文本片段。
                        if live is not None:
                            # 先固定工具调用前的正文，避免后续刷新把它画到工具结果下面。
                            live.update(Text(""), refresh=True)
                            live.stop()
                            if display_parts:
                                self._console.print(Markdown("".join(display_parts), code_theme="monokai"))
                        self.show_tool_execution(event)
                        display_parts.clear()
                        next_refresh = 0.0
                        if live is not None:
                            live.update(Text(""))
                            live.start(refresh=False)
                        continue
                    parts.append(event.text)
                    display_parts.append(event.text)
                    if live is None:
                        print(event.text, end="", flush=True)
                    elif (now := monotonic()) >= next_refresh:
                        # 用累计的正文渲染，Markdown 标记可能跨越多个分片。
                        live.update(self._reply_preview("".join(display_parts)), refresh=True)
                        next_refresh = now + 0.08
            finally:
                answer = "".join(parts)
                if live is not None:
                    # 先移除有高度限制的预览，再将完整正文一次写入滚动区。
                    # 出错时也保留已收到的正文，便于用户查看中断位置。
                    live.update(Text(""), refresh=True)
                    live.stop()
                    if display_parts:
                        self._console.print(Markdown("".join(display_parts), code_theme="monokai"))

        return answer, usage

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

    def show_usage(self, tokens: StreamEnd) -> None:
        prompt_usage = "未知" if tokens.prompt_tokens is None else f"{tokens.prompt_tokens} tokens"
        completion_usage = "未知" if tokens.completion_tokens is None else f"{tokens.completion_tokens} tokens"
        usage = f"输入: {prompt_usage}，输出: {completion_usage}"
        if self._output is None:
            print(f"\n{usage}")
            return
        self._print([("class:muted", f"\n  {usage}")], end="\n\n")

    def _print(self, fragments: list[tuple[str, str]], end: str = "\n") -> None:
        print_formatted_text(FormattedText(fragments), end=end, output=self._output, style=STYLE)
