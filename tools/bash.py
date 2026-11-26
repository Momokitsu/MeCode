'''
bash工具:
使用已安装的 Git Bash，在项目根目录执行命令。
默认超时 30 秒，允许 1～600 秒。
合并标准输出和错误输出，返回输出及退出码。
非零退出码作为执行反馈返回。超时、启动失败和参数错误返回 is_error=True。
'''


import subprocess
from tempfile import TemporaryFile

from config import PROJECT_ROOT
from conversation import ToolResult

BASH_EXECUTABLE = r"C:\Program Files\Git\bin\bash.exe"

def bash(command: str, timeout: int = 30) -> tuple[str, int]:
    """执行 Bash 命令，通过临时文件收集输出。"""
    if not command.strip():
        raise ValueError("command 不能为空")
    if not 1 <= timeout <= 600:
        raise ValueError("timeout 必须在 1～600 秒之间")

    # 标准输出和错误输出写入同一临时文件。
    # with 结束时自动关闭文件。
    with TemporaryFile(mode="w+b", dir=PROJECT_ROOT) as output_file:
        process = subprocess.Popen(
            [
                BASH_EXECUTABLE,
                "--noprofile",
                "--norc",
                "-c",
                command,
            ],
            cwd=PROJECT_ROOT,
            stdout=output_file,
            stderr=subprocess.STDOUT,
        )

        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # 清理命令本身也设置等待上限。
            cleanup = subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )

            if cleanup.returncode != 0:
                raise OSError(
                    f"命令已超时，结束进程树失败，taskkill 退出码为 {cleanup.returncode}"
                )

            # 回收 Bash 进程，避免无限等待。
            process.wait(timeout=1)
            raise

        # 进程结束后，从文件开头读取并解码输出。
        output_file.seek(0)
        output = output_file.read().decode("utf-8", errors="replace")

    if len(output) > 10000:
        output = (
            output[:2000]
            + "\n……中间输出已省略……\n"
            + output[-8000:]
        )

    return output, process.returncode


def _run_bash(arguments: dict[str, object]) -> ToolResult:
    """校验模型参数，将执行结果或异常转换成 ToolResult。"""
    if "command" not in arguments:
        return ToolResult(content="缺少参数 command", is_error=True)

    command = arguments["command"]
    timeout = arguments.get("timeout", 30)

    if type(command) is not str:
        return ToolResult(content="参数 command 需为字符串", is_error=True)
    if type(timeout) is not int:
        return ToolResult(content="参数 timeout 需为整数", is_error=True)

    try:
        output, exit_code = bash(command, timeout=timeout)
    except subprocess.TimeoutExpired:
        return ToolResult(
            content=f"命令执行超过 {timeout} 秒，已请求结束进程树",
            is_error=True,
        )
    except (OSError, ValueError) as exc:
        return ToolResult(content=str(exc), is_error=True)

    # 退出码和命令输出一起交给模型，供它判断后续动作。
    return ToolResult(content=f"退出码 {exit_code}\n{output}")

# 名称、描述、参数和执行入口在工具模块内一起维护。
TOOL = {
    "name": "bash",
    "description": "使用 Git Bash 在 MeCode 项目根目录执行 Bash 命令。返回合并的标准输出、错误输出和退出码。timeout 默认 30 秒，最多 600 秒，超时会结束进程树。长输出保留前 2000 和后 8000 字符。",
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "minLength": 1,
            },
            "timeout": {
                "type": "integer",
                "minimum": 1,
                "maximum": 600,
                "default": 30,
            },
        },
        "required": ['command'],
    },
    "execute": _run_bash,
}
