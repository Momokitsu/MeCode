"""MeCode 的共用配置。"""

from pathlib import Path


# 根据代码所在位置确定根目录，启动程序的终端目录不会改变这个值。
PROJECT_ROOT = Path(__file__).resolve().parent


# 文件名搜索和内容搜索使用同一份目录排除设置。
SKIP_DIRS = {".git", "node_modules", ".idea", "vendor", "__pycache__", ".venv", "venv"}


# 一轮用户输入最多触发多少次模型请求。
MAX_ITERATIONS = 50


# 连续未知工具次数上限
MAX_CONSECUTIVE_UNKNOWN = 3


# 运行期间检查 Esc 按键的间隔，使用等待事件避免线程空转。
ESC_POLL_INTERVAL = 0.05


# Bash 工具的子进程生命周期管理
BASH_POLL_INTERVAL = 0.1 # 子进程轮询间隔即每隔 0.1 秒检查一次子进程的运行状态和取消信号。
BASH_CLEANUP_TIMEOUT = 2.0 # 子进程清理超时时间, 给予进程一定的时间进行资源清理
BASH_REAP_TIMEOUT = 1.0 # 子进程回收超时时间


# 多线程
MAX_TOOL_WORKERS = 4 # 同时执行的工具数
TOOL_POLL_INTERVAL = 0.05 # 控制主线程检查取消和完成情况的间隔


# Plan 模式允许的工具
PLAN_ALLOWED_TOOLS = frozenset({
    "read_file",
    "glob",
    "grep",
})


# 单次 Git 环境探测命令的超时时间。
GIT_CONTEXT_TIMEOUT = 2.0


# 规划模式首次请求发完整提醒，此后每隔 5 次请求重复。
PLAN_REMINDER_INTERVAL = 5