"""只连接回环地址，验证 SDK 的真实 Streamable HTTP 传输和认证头。"""

import json
import os
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch

from mecode.MCP.mcp_config import MCPServerConfig
from mecode.MCP.mcp_runtime import MCPRuntime


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def do_GET(self):
        self.send_error(405)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((data["method"], self.headers.get("Authorization")))
        if "id" not in data:
            self.send_response(202)
            self.end_headers()
            return
        result = {
            "initialize": dict(
                protocolVersion="2025-11-25",
                capabilities={"tools": {}},
                serverInfo=dict(name="local", version="1"),
            ),
            "tools/list": dict(tools=[dict(name="test", inputSchema={"type": "object"})]),
            "tools/call": dict(content=[dict(type="text", text="ok")]),
        }[data["method"]]
        raw = json.dumps(dict(jsonrpc="2.0", id=data["id"], result=result)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TransportTests(unittest.TestCase):
    def test_sdk_http_local_only(self):
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        server.calls = []
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        with patch.dict(os.environ, LOCAL_BEARER="test-only"):
            runtime = MCPRuntime(
                MCPServerConfig(
                    "http",
                    url=f"http://127.0.0.1:{server.server_port}/mcp",
                    bearer_env="LOCAL_BEARER",
                    startup_timeout=6,
                    call_timeout=3,
                )
            )
            try:
                self.assertEqual(runtime.start()[0]["name"], "test")
                self.assertEqual(runtime.call_tool("test", {}).content, "ok")
                self.assertEqual([name for name, _ in server.calls].count("tools/call"), 1)
                self.assertTrue(all(auth == "Bearer test-only" for _, auth in server.calls))
            finally:
                runtime.close()
            self.assertFalse(runtime._thread.is_alive())
