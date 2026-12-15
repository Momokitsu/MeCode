"""MeCode 的共用配置。"""

from pathlib import Path

# 安装路径仅用于程序资源。实际会话由 Settings 指定工作区。
INSTALL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path.cwd().resolve()


# 两种协议使用相同的模型和服务地址。
MODEL_NAME = "deepseek-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"


# 文件名搜索和内容搜索使用同一份目录排除设置。
SKIP_DIRS = {".git", "node_modules", ".idea", "vendor", "__pycache__", ".venv", "venv"}


# 一轮用户输入最多触发多少次模型请求。
MAX_ITERATIONS = 50


# 连续未知工具次数上限
MAX_CONSECUTIVE_UNKNOWN = 3


# 运行期间检查 Esc 按键的间隔，使用等待事件避免线程空转。
ESC_POLL_INTERVAL = 0.05


# Bash 进程的检查间隔和清理超时，单位为秒。
BASH_POLL_INTERVAL = 0.1  # 检查进程状态和取消信号的间隔
BASH_CLEANUP_TIMEOUT = 2.0  # 等待结束进程树的最长时间
BASH_REAP_TIMEOUT = 1.0  # 等待进程退出的最长时间


# 工具并发执行
MAX_TOOL_WORKERS = 4  # 同时执行的工具数
TOOL_POLL_INTERVAL = 0.05  # 主线程检查取消和完成情况的间隔，单位为秒


# Plan 模式允许的工具
PLAN_ALLOWED_TOOLS = frozenset(
    {
        "read_file",
        "glob",
        "grep",
    }
)


# 单次 Git 环境探测命令的超时时间。
GIT_CONTEXT_TIMEOUT = 2.0


# 规划模式首次请求发完整提醒，此后每隔 5 次请求重复。
PLAN_REMINDER_INTERVAL = 5


# 文件工具允许访问的根目录。
PERMISSION_ROOT = PROJECT_ROOT


# Bash 规则按完整命令匹配，例如 ("deny", "git push --force")。
BASH_PERMISSION_RULES: tuple[tuple[str, str], ...] = ()


# MCP 配置
MCP_STARTUP_TIMEOUT = 30.0
MCP_CALL_TIMEOUT = 30.0
MCP_CLOSE_TIMEOUT = 10.0
