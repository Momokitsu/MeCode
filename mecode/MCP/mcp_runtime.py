"""把异步 MCP 会话接到同步调用入口。

对话中的调用先经过工具注册表的模式、参数和权限检查。
"""

import asyncio
import json
import math
import os
import tempfile
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Literal

import httpx
from anyio import BrokenResourceError, ClosedResourceError, EndOfStream

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, CallToolResult, PaginatedRequestParams
from mecode.config import TOOL_POLL_INTERVAL
from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import ToolResult
from mecode.security import endpoint

from .mcp_config import MCPServerConfig


class MCPRuntimeError(RuntimeError):
    def __init__(self, message: str, *, phase: Literal["startup", "close"]):
        super().__init__(message)
        self.phase = phase


def json_copy(value):
    """只接受 JSON 类型，不让编码器悄悄把整数键、元组等转换掉。"""

    def check(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for child in item:
                check(child)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                check(child)
            return
        raise ValueError("参数必须由有效的 JSON 类型组成")

    check(value)
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _convert_result(result: CallToolResult) -> ToolResult:
    parts = []
    unsupported = False
    for block in result.content:
        if block.type == "text":
            parts.append(block.text)
        else:
            unsupported = True
            parts.append(f"[未支持的 MCP 内容：{block.type}，结果不完整]")
    if result.structuredContent is not None:
        parts.append(
            "结构化结果：\n"
            + json.dumps(
                result.structuredContent,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    kind = "mcp_tool_error" if result.isError else ("unsupported_content" if unsupported else None)
    text = "\n".join(parts)
    if result.isError:
        # OpenAI 的 tool 消息只有正文，错误也要在正文中看得出来。
        text = "MCP 工具执行失败：" + (text or "服务器未返回错误详情")
    return ToolResult(
        text if parts or result.isError else "工具执行完成，未返回内容", bool(kind), kind
    )


def _validated_config(config: MCPServerConfig) -> MCPServerConfig:
    if config.url:
        endpoint(config.url)
        if config.bearer_env and not os.getenv(config.bearer_env):
            raise ValueError("缺少 MCP Bearer 认证环境变量")
    for name in ("server_id", "command"):
        value = getattr(config, name)
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError(f"{name} 必须是非空字符串")
    if not isinstance(config.args, tuple) or not all(
        isinstance(arg, str) and "\0" not in arg for arg in config.args
    ):
        raise ValueError("args 必须是字符串元组")
    for name in ("startup_timeout", "call_timeout", "close_timeout"):
        value = getattr(config, name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} 必须是有限正数")
    if not isinstance(config.env, dict) or not isinstance(config.env_from_host, tuple):
        raise ValueError("env 必须是字典，env_from_host 必须是元组")
    names = [*config.env, *config.env_from_host]
    if any(not isinstance(key, str) or not key or "=" in key or "\0" in key for key in names):
        raise ValueError("环境变量名称无效")
    normalized = [key.upper() if os.name == "nt" else key for key in names]
    if len(set(normalized)) != len(names):
        raise ValueError("环境变量名称重复")
    env = dict(config.env)
    for key in config.env_from_host:
        if key not in os.environ:
            raise ValueError(f"缺少环境变量：{key}")
        env[key] = os.environ[key]
    if any(not isinstance(value, str) or "\0" in value for value in env.values()):
        raise ValueError("环境变量值必须是有效字符串")
    cwd = Path(config.cwd).resolve()
    if not cwd.is_dir():
        raise ValueError("MCP 工作目录不存在")
    return replace(config, cwd=cwd, env=env, env_from_host=())


class MCPRuntime:
    def __init__(self, config: MCPServerConfig):
        self._config = _validated_config(config)
        self._lock = threading.RLock()
        self._operation = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._loop = None
        self._owner = None
        self._queue = None
        self._started = False
        self._available = False
        self._exiting = False
        self._cancel_sent = False
        self._failure = None
        self._cleanup_error = None
        self._startup = Future()
        self._tools = {}

    @property
    def server_id(self) -> str:
        return self._config.server_id

    @property
    def is_available(self) -> bool:
        with self._lock:
            return self._available and not self._stop.is_set()

    @property
    def failure_reason(self) -> str | None:
        with self._lock:
            return self._failure

    def start(self, *, cancel_token: CancellationToken | None = None) -> list[dict]:
        if not self._operation.acquire(blocking=False):
            raise RuntimeError("MCP 运行时不支持并发操作")
        launched = False
        try:
            if cancel_token:
                cancel_token.raise_if_cancelled()
            with self._lock:
                if self._started or self._stop.is_set():
                    raise RuntimeError("MCPRuntime 实例只能启动一次")
                self._started = True
                self._thread = threading.Thread(
                    target=self._thread_main,
                    name=f"MeCode-MCP-{self._config.server_id}",
                )
                self._thread.start()
                launched = True
            deadline = time.monotonic() + self._config.startup_timeout
            while True:
                if cancel_token:
                    cancel_token.raise_if_cancelled()
                if not self._startup.done() and time.monotonic() >= deadline:
                    raise MCPRuntimeError("MCP 启动超时", phase="startup")
                try:
                    return deepcopy(self._startup.result(timeout=TOOL_POLL_INTERVAL))
                except FutureTimeout:
                    continue
        except BaseException:
            # 重复 start 的误用不能关闭原本正常运行的会话。
            if launched:
                self.close()
            raise
        finally:
            self._operation.release()

    def call_tool(
        self,
        remote_name: str,
        arguments: dict[str, object],
        *,
        cancel_token: CancellationToken | None = None,
    ) -> ToolResult:
        if not self._operation.acquire(blocking=False):
            raise RuntimeError("MCP 运行时不支持并发操作")
        request = {"future": Future(), "sent": False}
        try:
            if cancel_token and cancel_token.is_cancelled:
                return ToolResult("调用已取消，未执行", True, "cancelled")
            if not self.is_available or remote_name not in self._tools:
                return ToolResult("MCP 工具当前不可用", True, "tool_unavailable")
            try:
                if type(arguments) is not dict:
                    raise ValueError("参数必须是 JSON 对象")
                request.update(name=remote_name, arguments=json_copy(arguments), token=cancel_token)
            except (ValueError, TypeError, RecursionError):
                return ToolResult("MCP 参数必须是有效的 JSON 对象", True, "invalid_arguments")
            with self._lock:
                if not self.is_available:
                    return ToolResult("MCP 工具当前不可用", True, "tool_unavailable")
                self._loop.call_soon_threadsafe(self._queue.put_nowait, request)
            while True:
                # 已提交的完整结果优先于取消。
                if request["future"].done():
                    result = request["future"].result()
                    if not self.is_available:
                        self.close()
                    return result
                if cancel_token and cancel_token.is_cancelled:
                    self.close()
                    if request["future"].done():
                        return request["future"].result()
                    text = "服务端执行状态未知；本次未自动重试" if request["sent"] else "未执行"
                    return ToolResult(f"调用已取消，{text}", True, "cancelled")
                if self._thread and not self._thread.is_alive():
                    self.close()
                    return ToolResult("MCP 连接已关闭，执行状态未知", True, "mcp_connection_error")
                try:
                    request["future"].result(timeout=TOOL_POLL_INTERVAL)
                except FutureTimeout:
                    pass
        except KeyboardInterrupt:
            self.close()
            raise
        finally:
            self._operation.release()

    def close(self) -> None:
        with self._lock:
            self._stop.set()
            self._available = False
            thread = self._thread
            if self._loop and not self._loop.is_closed():
                try:
                    self._loop.call_soon_threadsafe(self._request_stop)
                except RuntimeError:
                    # 检查之后事件循环可能刚好关闭，仍要在下面等待线程结束。
                    if not self._loop.is_closed():
                        raise
        if thread:
            deadline = time.monotonic() + self._config.close_timeout
            interrupted = False
            while thread.is_alive() and time.monotonic() < deadline:
                try:
                    thread.join(min(TOOL_POLL_INTERVAL, max(0, deadline - time.monotonic())))
                except KeyboardInterrupt:
                    # 收尾期间再次按 Ctrl+C，也先完成资源回收。
                    interrupted = True
            if thread.is_alive():
                raise MCPRuntimeError("MCP 清理超时，后台线程尚未退出", phase="close")
            if self._cleanup_error:
                raise MCPRuntimeError(self._cleanup_error, phase="close")
            if interrupted:
                raise KeyboardInterrupt

    def _request_stop(self):
        # 只取消一次；后续 close 不得再次打断 SDK 的 finally。
        if self._owner and not self._owner.done() and not self._exiting and not self._cancel_sent:
            self._cancel_sent = True
            self._owner.cancel()

    def _thread_main(self):
        try:
            asyncio.run(self._serve())
        except BaseException as exc:
            self._failure = f"MCP 后台任务失败（{type(exc).__name__}）"
        finally:
            with self._lock:
                self._available = False
                self._loop = None
            if not self._startup.done():
                self._startup.set_exception(
                    MCPRuntimeError(self._failure or "MCP 启动已取消", phase="startup")
                )

    @asynccontextmanager
    async def _transport(self, parameters, stderr_file):
        """保持传输、ClientSession 与清理在同一个 asyncio Task 中。"""
        config = self._config
        if config.url:
            headers = {}
            if config.bearer_env:
                headers["Authorization"] = "Bearer " + os.environ[config.bearer_env]
            async with httpx.AsyncClient(
                headers=headers,
                timeout=config.call_timeout,
                follow_redirects=False,
                trust_env=False,
            ) as http:
                async with streamable_http_client(config.url, http_client=http) as (read, write, _):
                    yield read, write
        else:
            async with stdio_client(parameters, errlog=stderr_file) as streams:
                yield streams

    async def _serve(self):
        self._loop = asyncio.get_running_loop()
        self._owner = asyncio.current_task()
        self._queue = asyncio.Queue()
        if self._stop.is_set():
            return
        parameters = StdioServerParameters(
            command=self._config.command,
            args=list(self._config.args),
            cwd=self._config.cwd,
            env=self._config.env,
        )
        ready = False
        try:
            # 超时作用域包住完整资源生命周期，避免跨作用域退出 SDK 上下文。
            async with asyncio.timeout(self._config.startup_timeout) as startup_deadline:
                with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stderr_file:
                    async with self._transport(parameters, stderr_file) as (read, write):
                        async with ClientSession(read, write) as session:
                            try:
                                initialized = await session.initialize()
                                if initialized.capabilities.tools is None:
                                    raise ValueError("Server 未提供 tools 能力")
                                definitions = await self._discover(session)
                                with self._lock:
                                    if self._stop.is_set():
                                        return
                                    self._tools = {item["name"]: item for item in definitions}
                                    self._available = True
                                startup_deadline.reschedule(None)
                                ready = True
                                self._startup.set_result(deepcopy(definitions))
                                while not self._stop.is_set():
                                    # Server 在两轮之间退出时，SDK 也会关闭 stdout 对应的发送端。
                                    # 只查看流状态，不与 ClientSession 抢读，也不发送心跳。
                                    if read.statistics().open_send_streams == 0:
                                        self._failure = "MCP 服务已断开"
                                        break
                                    try:
                                        async with asyncio.timeout(0.25):
                                            request = await self._queue.get()
                                    except TimeoutError:
                                        continue
                                    if self._stop.is_set():
                                        break
                                    if request["token"] and request["token"].is_cancelled:
                                        request["future"].set_result(
                                            ToolResult("调用已取消，未执行", True, "cancelled")
                                        )
                                        continue
                                    request["sent"] = True
                                    result, fatal = await self._invoke(session, request)
                                    if fatal:
                                        self._failure = result.content
                                        self._available = False
                                    request["future"].set_result(result)
                                    if fatal:
                                        break
                            finally:
                                self._available = False
                                self._exiting = True
        except asyncio.CancelledError:
            if not self._stop.is_set():
                self._failure = "MCP 会话意外结束"
        except Exception as exc:
            # 错误组来自 SDK 的任务组；不把原始异常正文中的参数或凭据输出。
            self._failure = f"MCP {'连接' if ready else '启动'}失败（{type(exc).__name__}）"
            if self._exiting and ready:
                self._cleanup_error = "MCP 会话退出异常，无法确认完整清理"

    async def _discover(self, session) -> list[dict]:
        definitions, names, cursors = [], set(), set()
        cursor = None
        while True:
            page = await session.list_tools(
                params=PaginatedRequestParams(cursor=cursor) if cursor is not None else None
            )
            if len(definitions) + len(page.tools) > 1000 or len(cursors) > 100:
                raise ValueError("发现的工具或分页过多")
            for tool in page.tools:
                if tool.name in names:
                    raise ValueError("Server 返回重复工具名")
                names.add(tool.name)
                definitions.append(tool.model_dump(mode="json", by_alias=True, exclude_none=True))
            cursor = page.nextCursor
            if cursor is None:
                return definitions
            if cursor in cursors:
                raise ValueError("Server 返回重复分页游标")
            cursors.add(cursor)

    async def _invoke(self, session, request):
        try:
            async with asyncio.timeout(self._config.call_timeout):
                raw = await session.call_tool(
                    request["name"],
                    arguments=request["arguments"],
                    read_timeout_seconds=timedelta(seconds=self._config.call_timeout),
                )
                return _convert_result(raw), False
        except TimeoutError:
            kind = "mcp_timeout"
        except McpError as exc:
            kind = (
                "mcp_timeout"
                if exc.error.code == 408
                else (
                    "mcp_connection_error"
                    if exc.error.code == CONNECTION_CLOSED
                    else "mcp_protocol_error"
                )
            )
        except (OSError, EOFError, BrokenResourceError, ClosedResourceError, EndOfStream):
            kind = "mcp_connection_error"
        except Exception:
            kind = "mcp_protocol_error"
        labels = {
            "mcp_timeout": "调用超时",
            "mcp_connection_error": "连接中断",
            "mcp_protocol_error": "协议或结果校验失败",
        }
        return ToolResult(f"MCP {labels[kind]}，执行状态可能未知；本次未自动重试", True, kind), True
