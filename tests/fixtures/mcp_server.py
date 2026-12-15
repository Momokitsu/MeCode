"""仅供回归测试的 MCP Server；所有标记写入测试提供的临时目录。"""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

root = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "normal"
(root / "server.pid").write_text(str(os.getpid()))
if mode == "startup_wait":
    time.sleep(60)
if mode == "exit":
    sys.exit(2)

server = Server("mecode-test", version="1")
names = [
    "add",
    "echo",
    "fail",
    "wait",
    "multi_text",
    "structured",
    "unsupported",
    "disconnect",
    "child",
    "context",
]


@server.list_tools()
async def list_tools(request: types.ListToolsRequest) -> types.ListToolsResult:
    cursor = request.params.cursor if request.params else None
    if mode == "list_wait":
        await asyncio.sleep(60)
    if mode == "idle_exit" and cursor is not None:
        asyncio.get_running_loop().call_later(0.5, os._exit, 0)
    selected = names[:4] if cursor is None else names[4:]
    if mode == "duplicate" and cursor is not None:
        selected = ["add"]
    if mode == "cursor":
        selected = ["first" if cursor is None else "second"]
    return types.ListToolsResult(
        tools=[
            types.Tool(name=name, description=name, inputSchema={"type": "object"})
            for name in selected
        ],
        nextCursor="page2" if cursor is None or mode == "cursor" else None,
    )


@server.call_tool(validate_input=False)
async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
    with (root / "calls.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps({"name": name, "arguments": arguments}) + "\n")
    print("测试日志，不应进入协议正文", file=sys.stderr, flush=True)
    if name == "disconnect":
        os._exit(3)
    if name == "child":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        (root / "child.pid").write_text(str(child.pid))
        # 保持父进程存活，覆盖 SDK 的强制回收进程树路径。
        await asyncio.sleep(60)
    if name == "wait":
        (root / "entered").write_text("yes")
        await asyncio.sleep(60)
    if name == "multi_text":
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=x) for x in ["第一段", "第二段"]]
        )
    if name == "structured":
        return types.CallToolResult(content=[], structuredContent={"sum": 5})
    if name == "unsupported":
        return types.CallToolResult(
            content=[types.ImageContent(type="image", data="AA==", mimeType="image/png")]
        )
    if name == "context":
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "cwd": os.getcwd(),
                            "explicit": os.getenv("MECODE_TEST_EXPLICIT"),
                            "host": os.getenv("MECODE_TEST_HOST"),
                            "private": os.getenv("MECODE_TEST_PRIVATE"),
                        }
                    ),
                )
            ]
        )
    text = (
        str(arguments["a"] + arguments["b"])
        if name == "add"
        else json.dumps(arguments, ensure_ascii=False)
    )
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)], isError=name == "fail"
    )


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


asyncio.run(main())
