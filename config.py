"""MeCode 的共用配置。"""

from pathlib import Path


# 根据代码所在位置确定根目录，启动程序的终端目录不会改变这个值。
PROJECT_ROOT = Path(__file__).resolve().parent

# 文件名搜索和内容搜索使用同一份目录排除设置。
SKIP_DIRS = {".git", "node_modules", ".idea", "vendor", "__pycache__", ".venv", "venv"}
