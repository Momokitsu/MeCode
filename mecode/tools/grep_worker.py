"""隔离执行正则搜索。只通过标准输入接收 JSON，输出交还父进程。"""

import json
import sys
from pathlib import Path

from .grepfile import grep

if __name__ == "__main__":
    pattern, path, include, root = json.load(sys.stdin)
    print(grep(pattern, path, include, root=Path(root)), end="")
