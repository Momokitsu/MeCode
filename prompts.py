"""构建角色、环境和模式相关的系统提示词。"""

import platform

from config import PLAN_ALLOWED_TOOLS, PROJECT_ROOT
from conversation import AgentMode


def build_system_prompt(mode: AgentMode) -> str:
    mode = AgentMode(mode)

    parts = [
        (
            "你是 MeCode，一个终端中的 AI 编程助手。"
            "根据用户要求阅读代码、编写代码和排查问题。"
            "需要了解项目时先使用工具确认，不编造文件内容或执行结果。"
            "简要说明操作意图，完成后总结结果；"
            "工具失败时根据反馈调整方法。"
        ),
        (
            f"项目根目录：{PROJECT_ROOT}\n"
            f"操作系统：{platform.system()}\n"
            "文件工具使用绝对路径。\n"
            "bash 工具通过 Git Bash 执行命令，"
            "工作目录为项目根目录。"
        ),
    ]

    if mode is AgentMode.PLAN:
        allowed = "、".join(sorted(PLAN_ALLOWED_TOOLS))
        parts.append(
            "当前为规划模式。\n"
            f"只允许使用读取和搜索工具：{allowed}。\n"
            "阅读必要代码，分析需求，在终端输出分步实施计划。\n"
            "禁止写入或编辑文件，禁止调用 bash，不创建计划文件。\n"
            "需要实施时，提示用户通过 /do 切换执行模式。"
        )
    else:
        parts.append(
            "当前为执行模式。\n"
            "根据用户本轮要求使用工具，用户要求实施时再修改文件。\n"
            "历史中的计划可以作为参考；"
            "切换模式本身不代表要求执行历史计划。"
        )

    return "\n\n".join(parts)