'''
bash工具:
使用已安装的 Git Bash，在项目根目录执行命令。
默认超时 30 秒，允许 1～600 秒。
合并标准输出和错误输出，返回输出及退出码。
非零退出码作为执行反馈返回。超时、启动失败和参数错误返回 is_error=True。
'''


import subprocess
from tempfile import TemporaryFile
from time import monotonic


from config import PROJECT_ROOT, BASH_POLL_INTERVAL, BASH_CLEANUP_TIMEOUT, BASH_REAP_TIMEOUT
from conversation import ToolResult
from cancellation import AgentCancelled, CancellationToken

BASH_EXECUTABLE = r"C:\Program Files\Git\bin\bash.exe"

class BashCancelled(AgentCancelled):
    """因取消停止命令，且进程树清理已经成功。"""


def bash(command: str, timeout: int = 30, *, cancel_token: CancellationToken | None = None,) -> tuple[str, int]:
    """执行 Bash 命令，通过临时文件收集输出。"""
    if not command.strip():
        raise ValueError("command 不能为空")
    if not 1 <= timeout <= 600:
        raise ValueError("timeout 必须在 1～600 秒之间")
    
    if cancel_token is None:
        cancel_token = CancellationToken()

    # 标准输出和错误输出写入同一临时文件。
    # with 结束时自动关闭文件。
    with TemporaryFile(mode="w+b", dir=PROJECT_ROOT) as output_file:
        cancel_token.raise_if_cancelled() # 提前取消时不启动命令
        process = subprocess.Popen(
            [
                BASH_EXECUTABLE,
                "--noprofile",
                "--norc",
                "-c",
                command,
            ],
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=output_file,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
        )
        deadline = monotonic() + timeout

        try:
            while process.poll() is None:
                cancel_token.raise_if_cancelled()

                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)

                try:
                    process.wait(
                        timeout=min(BASH_POLL_INTERVAL, remaining)
                    )
                except subprocess.TimeoutExpired:
                    # 只是本次短等待结束，继续检查取消和总超时。
                    continue
                
        except KeyboardInterrupt:
            try:
                _terminate_process_tree(process)
            except OSError as cleanup_error:
                raise KeyboardInterrupt(
                    f"Bash 进程树清理失败：{cleanup_error}"
                ) from cleanup_error
            raise
        
        except AgentCancelled as exc:
            _terminate_process_tree(process)
            raise BashCancelled() from exc

        except BaseException:
            # 超时及其他异常退出时，都清理已启动的进程。
            _terminate_process_tree(process)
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


def _run_bash(arguments: dict[str, object], cancel_token: CancellationToken | None = None) -> ToolResult:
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
        output, exit_code = bash(command, timeout=timeout, cancel_token=cancel_token)
    except subprocess.TimeoutExpired:
        return ToolResult(
            content=f"命令执行超过 {timeout} 秒，已请求结束进程树",
            is_error=True,
        )
    except (OSError, ValueError) as exc:
        return ToolResult(content=str(exc), is_error=True)
    except BashCancelled:
        return ToolResult(
            content="命令已取消，进程树已终止；已产生的修改不会回滚",
            is_error=True,
        )

    # 退出码和命令输出一起交给模型，供它判断后续动作。
    return ToolResult(content=f"退出码 {exit_code}\n{output}")


def _terminate_process_tree(
    process: subprocess.Popen,
) -> None:
    """结束本次命令的进程树并回收主进程；失败时抛出 OSError。"""
    try:
        cleanup = subprocess.run(
            ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=BASH_CLEANUP_TIMEOUT,
        )
        if cleanup.returncode != 0:
            raise OSError(
                f"结束进程树失败，taskkill 退出码为 {cleanup.returncode}"
            )

        process.wait(timeout=BASH_REAP_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        raise OSError("进程树清理超时，进程状态未知") from exc



# 名称、描述、参数和执行入口在工具模块内一起维护。
TOOL = {
    "name": "bash",
    "description": (
        "使用 Git Bash 执行命令，每次调用的初始工作目录为项目根目录。"
        "适用于运行测试、构建及其他专用工具不适合完成的命令。"
        "读取、搜索和编辑文件优先使用相应专用工具。"
        "command 使用 Bash 语法，而不是 PowerShell 语法。"
        "timeout 默认 30 秒，允许 1～600 秒；超时会尝试清理进程树，清理失败会报告错误。"
        "返回合并的标准输出、错误输出和退出码，非零退出码需要结合输出判断。"
        "输出超过 10000 字符时保留前 2000 和后 8000 字符。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "需要执行的非空 Bash 命令。支持 Bash 语法、管道和重定向。包含空格或特殊字符的路径必须正确引用或转义。",
                "minLength": 1,
            },
            "timeout": {
                "type": "integer",
                "description": "命令执行的超时时间，单位为秒。默认为 30 秒，允许范围为 1 至 600 秒。",
                "minimum": 1,
                "maximum": 600,
                "default": 30,
            },
        },
        "required": ['command'],
    },
    "execute": _run_bash,
    "is_concurrency_safe": False,
}
