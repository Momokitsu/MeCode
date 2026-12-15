"""本地教学服务。协议使用标准输出，请勿向 stdout 打印日志。"""

import asyncio

from mcp.server.fastmcp import FastMCP

server = FastMCP("MeCode demo")


@server.tool()
def add(a: int, b: int) -> str:
    """计算两个整数的和。"""
    return str(a + b)


@server.tool()
async def wait(seconds: int) -> str:
    """等待 1 至 20 秒，用于体验取消和错误处理。"""
    if not 1 <= seconds <= 20:
        raise ValueError("等待时间应在 1 至 20 秒之间")
    await asyncio.sleep(seconds)
    return f"已等待 {seconds} 秒"


if __name__ == "__main__":
    server.run(transport="stdio")
