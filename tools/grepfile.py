'''
搜索文件：
检查绝对路径，不符合时抛出 ValueError。
用 re.compile(pattern) 编译正则。表达式不合法时，让 re.error 向外抛。
读取前 512 字节，含 b"\x00" 就返回空列表，跳过二进制文件。
用 UTF-8 打开文件，再用 enumerate(file, start=1) 逐行搜索：

搜索目录：
先执行 re.compile(pattern)，确保即使目录为空，非法正则也会报错。
确定搜索路径并检查绝对路径、是否存在。
路径是文件时，直接调用 grep_file()。
路径是目录时，用 checked_glob_files 查找候选文件，检查路径权限并跳过排除目录。
逐个调用 grep_file()，把非空结果加入总结果。
所有文件合计最多 100 条，达到上限就结束。
拼接结果，没有结果时返回提示。
'''

import re
from time import monotonic
from pathlib import Path

from conversation import ToolResult
from cancellation import CancellationToken
from config import PROJECT_ROOT, PERMISSION_ROOT
from permissions import check_path_permission, PermissionPathError
from .file_search import checked_glob_files


def grep_file(path: str, pattern: str, *, root=None, token=None) -> list[str]:
    '''
        path: 文件的绝对路径。
        pattern: 正则表达式，例如 def  查找函数定义所在行。
        返回: 匹配行, 每行格式为 文件路径:行号:内容。没有匹配时返回空列表。
    ''' 
    target = Path(path)
    if not target.is_absolute():
        raise ValueError("文件路径必须为绝对路径")

    decision = check_path_permission(str(target), root=root or PERMISSION_ROOT)
    if decision.effect != "allow":
        raise PermissionPathError(decision.reason)

    pat = re.compile(pattern)

    with open(target, "rb") as f:
        lines = f.read(512)
        if b"\x00" in lines:
            return []

    matches: list[str] = []
    with open(target, "r", encoding="utf-8") as f:
        i = 0
        while line := f.readline(65537):
            i += 1
            if len(line) > 65536:
                raise ValueError("存在超过 65536 字符的行，请缩小搜索范围")
            if token:
                token.raise_if_cancelled()
            line = line.rstrip("\r\n")
            if pat.search(line):
                matches.append(f"{target}:{i}:{line}")
            if len(matches) >= 100:
                break

    return matches


def grep(pattern: str, path: str | None = None, include: str = "**/*", *, root=None, token=None) -> str:
    '''
        pattern: 搜索内容的正则表达式
        path: 绝对文件或目录路径，省略时用项目根目录
        include: 目录搜索时的文件名过滤，例如 **/*.py
        返回: 匹配行组成的字符串，格式沿用 grep_file()，没有匹配时返回 "未找到匹配内容"。
    '''
    include_path = Path(include)
    if not include or include_path.anchor or ".." in include_path.parts:
        raise ValueError("include 必须是搜索目录下的非空相对模式")

    re.compile(pattern)
    if path is None:
        target = root or PROJECT_ROOT
    else:
        target = Path(path)

    if not target.is_absolute():
        raise ValueError("文件路径必须为绝对路径")
    decision = check_path_permission(str(target), root=root or PERMISSION_ROOT)
    if decision.effect != "allow":
        raise PermissionPathError(decision.reason)

    results = []
    skipped = 0
    if target.is_file():
        results = grep_file(str(target), pattern, root=root, token=token)
    elif target.is_dir():
        candidates, skipped = checked_glob_files(target, include, root=root or PERMISSION_ROOT, token=token)
        for candidate in candidates:
            if len(results) >= 100:
                break

            try:
                matches = grep_file(str(candidate), pattern, root=root, token=token)
            except (PermissionPathError, UnicodeError, OSError):
                skipped += 1
                continue
            for line in matches:
                results.append(line)
                if len(results) >= 100:
                    break

    else:
        raise ValueError(f"不支持的路径类型: {target}")

    if not results:
        results.append("未找到匹配内容")
    if skipped:
        results.append(f"因路径限制或无法访问跳过 {skipped} 项")
    return "\n".join(results)


def _bounded_search(pattern, path, include, root, token, timeout=30):
    """复杂正则独立执行，避免回溯长期占用 GIL。取消和超时都回收子进程。"""
    from subprocess import Popen, DEVNULL, TimeoutExpired
    import sys
    import os
    import json
    from tempfile import TemporaryFile
    from workspace import clean_env
    script = ("import sys,json;sys.path.insert(0,sys.argv[1]);"
              "from tools.grepfile import grep,Path;"
              "p,s,i,r=json.load(sys.stdin);"
              "print(grep(p,s,i,root=Path(r)),end='')")
    with TemporaryFile() as input_file, TemporaryFile() as output:
        input_file.write(json.dumps([pattern, path, include, str(root)]).encode())
        input_file.seek(0)
        env = clean_env()
        if "MECODE_HOME" in os.environ:
            env["MECODE_HOME"] = str(Path(os.environ["MECODE_HOME"]).expanduser().resolve())
        proc = Popen([sys.executable, "-I", "-B", "-X", "utf8", "-c", script,
                      str(Path(__file__).resolve().parents[1])], env=env, cwd=root,
                     stdin=input_file, stdout=output, stderr=DEVNULL)
        try:
            deadline = monotonic() + timeout
            while proc.poll() is None:
                if token:
                    token.raise_if_cancelled()
                if monotonic() >= deadline:
                    raise ValueError("正则搜索超时，请简化表达式")
                try:
                    proc.wait(.05)
                except TimeoutExpired:
                    continue
            if proc.returncode:
                raise ValueError("搜索失败，请检查路径、编码与表达式")
            output.seek(0)
            return output.read(8388608).decode("utf-8", errors="replace")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def _run_grep(arguments: dict[str, object], cancel_token: CancellationToken | None = None, root=None) -> ToolResult:
    if "pattern" not in arguments:
        return ToolResult(content="缺少参数 pattern", is_error=True)

    pattern = arguments["pattern"]
    path = arguments.get("path")
    include = arguments.get("include", "**/*")

    if type(pattern) is not str:
        return ToolResult(content="参数 pattern 需为字符串", is_error=True)
    if path is not None and type(path) is not str:
        return ToolResult(content="参数 path 需为字符串", is_error=True)
    if type(include) is not str:
        return ToolResult(content="参数 include 需为字符串", is_error=True)

    try:
        re.compile(pattern)
        if root and re.escape(pattern) != pattern:
            content = _bounded_search(pattern, path, include, root, cancel_token)
        else:
            content = grep(pattern, path, include, root=root, token=cancel_token)
    except PermissionPathError as exc:
        return ToolResult(content=str(exc), is_error=True, error_kind="permission_denied")
    except (OSError, ValueError, re.error) as exc:
        return ToolResult(content=str(exc), is_error=True)

    return ToolResult(content=content)

# 名称、描述、参数和执行入口在工具模块内一起维护。
TOOL = {
    "name": "grep",
    "description": (
        "使用 Python 正则表达式搜索 UTF-8 文件内容，返回文件路径、行号和匹配行。"
        "搜索代码或文本内容时优先使用本工具，定位后可用 read_file 读取周围上下文。"
        "path 为可选的绝对文件或目录路径，省略时搜索项目根目录。"
        "目录搜索使用 include 过滤文件名，并排除 SKIP_DIRS 中的目录。"
        "跳过按当前规则识别的二进制文件，合计最多返回 100 条匹配。"
        "查找文件名应使用 glob。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "用于搜索文件内容的 Python 正则表达式。应遵循 Python re 模块的正则表达式语法。"
            },
            "path": {
                "type": "string",
                "description": "需要搜索的文件或目录的绝对路径。指定文件时搜索该文件，指定目录时搜索目录中的匹配文件。省略时使用当前项目根目录。"
            },
            "include": {
                "type": "string",
                "description": "目录搜索时用于筛选文件的相对 Glob 模式，例如 **/*.py 或 src/**/*.cpp。默认为 **/*，表示匹配搜索目录下的所有文件。",
                "default": "**/*",
            },
        },
        "required": ['pattern'],
    },
    "execute": _run_grep,
    "is_concurrency_safe": True,
}
