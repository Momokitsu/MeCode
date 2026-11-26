"""汇总各模块的工具定义，建立按名称查找的注册表。"""

from .readfile import TOOL as READ_FILE_TOOL
from .writefile import TOOL as WRITE_FILE_TOOL
from .editfile import TOOL as EDIT_FILE_TOOL
from .globfile import TOOL as GLOB_TOOL
from .grepfile import TOOL as GREP_TOOL
from .bash import TOOL as BASH_TOOL


TOOLS = {
    tool["name"]: tool
    for tool in (
        READ_FILE_TOOL,
        WRITE_FILE_TOOL,
        EDIT_FILE_TOOL,
        GLOB_TOOL,
        GREP_TOOL,
        BASH_TOOL,
    )
}
