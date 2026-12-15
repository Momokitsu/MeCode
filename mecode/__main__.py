"""支持 python -m mecode 启动。"""

from mecode.cli.app import cli

if __name__ == "__main__":
    raise SystemExit(cli())
