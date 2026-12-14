"""安装后从私有目录启动，避免 Windows 把 MCP/ 合入 SDK 的 mcp/。"""

from pathlib import Path
import sys


def run() -> int:
    # 保持与直接运行 main.py 相同的模块查找顺序，工作区仍由 CLI 决定。
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from main import cli
    return cli()
