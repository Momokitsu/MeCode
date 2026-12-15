"""保留源码启动方式，安装命令与本文件共享入口。"""

from mecode.cli.app import cli, main

__all__ = ["cli", "main"]

if __name__ == "__main__":
    raise SystemExit(cli())
