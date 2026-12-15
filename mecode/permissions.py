"""与协议无关的权限决策和默认策略。"""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PermissionEffect = Literal["allow", "deny", "ask"]


@dataclass(frozen=True)
class PermissionDecision:
    effect: PermissionEffect
    reason: str


def default_permission(tool_name: str, *, is_mcp: bool = False) -> PermissionDecision:
    """供前置检查通过、且用户规则未命中时使用。"""
    if is_mcp:
        return PermissionDecision(
            "ask", "外部服务独立运行，文件和网络访问不受内置工具的路径检查限制"
        )
    if tool_name in {"read_file", "glob", "grep"}:
        return PermissionDecision(
            effect="allow",
            reason="默认策略允许读取和搜索",
        )

    if tool_name in {"write_file", "edit_file"}:
        return PermissionDecision(
            effect="ask",
            reason="文件写入需要用户确认",
        )

    if tool_name == "delegate":
        return PermissionDecision("ask", "子任务将独立请求模型，可能产生额外费用")

    if tool_name == "bash":
        return PermissionDecision(
            effect="ask",
            reason="执行 Bash 命令需要用户确认",
        )

    return PermissionDecision(
        effect="deny",
        reason="工具没有已定义的权限策略",
    )


def resolve_permission_target(path: str, *, allow_missing: bool) -> Path:
    """
    将输入的路径解析为绝对路径。
    path: 文件工具传入的 Windows 绝对路径
    allow_missing: 是否允许目标或中间父目录不存在
    """
    if type(path) is not str or not path.strip():
        raise ValueError("路径必须是非空字符串。")

    windows_path = path.replace("/", "\\")
    if windows_path.startswith(("\\\\?\\", "\\\\.\\")):
        raise ValueError("不支持设备路径或拓展路径。")

    target = Path(path)
    if not target.is_absolute():
        raise ValueError("路径必须是绝对路径。")

    if ":" in target.root + str(target)[len(target.anchor) :]:
        raise ValueError("不支持备用数据流等特殊路径")

    if allow_missing:
        allow_missing_mode = getattr(os.path, "ALLOW_MISSING", None)
        if allow_missing_mode is None:
            raise OSError("当前 Python 不支持安全解析不存在的路径")
        resolved = os.path.realpath(target, strict=allow_missing_mode)
    else:
        resolved = os.path.realpath(target, strict=True)

    return Path(resolved)


def _is_reserved(part: str) -> bool:
    """兼容 Python 3.11、3.12 和新版 Windows 保留名检查。"""
    if hasattr(os.path, "isreserved"):
        return os.path.isreserved(part)
    return Path(part).is_reserved()


def check_path_permission(
    path: str,
    *,
    root: Path,
    allow_missing: bool = False,
) -> PermissionDecision:
    """根据路径检查权限，返回 PermissionDecision。"""
    try:
        if not root.is_absolute():
            raise ValueError("权限根目录必须是绝对路径")

        # 根目录本身必须存在，并且能够严格解析。
        resolved_root = root.resolve(strict=True)
        if not resolved_root.is_dir():
            raise ValueError("权限根目录不是目录")

        resolved_target = resolve_permission_target(
            path,
            allow_missing=allow_missing,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return PermissionDecision(
            effect="deny",
            reason=f"无法确认路径位置：{exc}",
        )

    if not resolved_target.is_relative_to(resolved_root):
        return PermissionDecision(
            effect="deny",
            reason=f"路径位于允许的项目目录之外：{resolved_target}",
        )

    if custom_home := os.environ.get("MECODE_HOME"):
        home = Path(custom_home).expanduser().resolve()
        if home.is_relative_to(resolved_root) and resolved_target.is_relative_to(home):
            return PermissionDecision("deny", "拒绝访问用户数据目录")
    for item in (Path(path), resolved_target):
        for part in item.parts[len(resolved_root.parts) :]:
            lower = part.lower().rstrip(" .")
            if (
                lower
                in {
                    ".git",
                    ".ssh",
                    ".aws",
                    ".mecode",
                    ".gnupg",
                    ".netrc",
                    ".npmrc",
                    "id_rsa",
                    "id_ed25519",
                    "credentials.json",
                    ".pypirc",
                }
                or lower.startswith(".env")
                or lower.endswith((".pem", ".key", ".pfx"))
                or _is_reserved(part)
                or part.rstrip(" .") != part
            ):
                return PermissionDecision("deny", "拒绝访问敏感文件或特殊路径")
    return PermissionDecision(
        effect="allow",
        reason=f"路径位于允许的项目目录内：{resolved_target}",
    )


class PermissionPathError(ValueError):
    """搜索根目录未通过路径权限检查。"""


_DANGEROUS_COMMANDS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\bgit\s+(?:reset\s+--hard|clean\s+-\w*f|push\b.*(?:--force| -f\b))"),
        "高风险 Git 操作",
    ),
    (
        re.compile(
            r"\b(?:shutdown|diskpart|format\.com)\b|\brm\s+(-\w+\s+)*(?:/|~|\$home)(?:\*|\s|$)"
        ),
        "高风险系统操作",
    ),
    (
        re.compile(r"\b(?:printenv|set|env)\s*(?:$|[|;&])|(?:api_key|private_key|\.env\b)"),
        "可能泄露凭据",
    ),
    (
        re.compile(r"\bmkfs(?:\.[\w-]+)?\b"),
        "检测到格式化文件系统命令",
    ),
    (
        re.compile(r"\bdd\b[^\n]*\bof=/dev/"),
        "检测到向设备写入的 dd 命令",
    ),
    (
        re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:ba)?sh\b"),
        "检测到下载内容直接交给 Shell 执行",
    ),
    (
        re.compile(r"\brm\s+-(?:rf|fr)\s+(?:/|~|\$HOME)(?=\s|$|[;&|])"),
        "检测到对根目录或用户主目录的递归强制删除",
    ),
)


def check_bash_command(command: str) -> PermissionDecision:
    """检查已知危险命令；未命中时仍需审批。"""
    if type(command) is not str or not command.strip():
        return PermissionDecision(
            effect="deny",
            reason="Bash 命令必须是非空字符串",
        )

    for pattern, reason in _DANGEROUS_COMMANDS:
        if pattern.search(command.casefold()):
            return PermissionDecision(
                effect="deny",
                reason=reason,
            )

    return PermissionDecision(
        effect="ask",
        reason="Bash 命令需要用户确认",
    )


def match_bash_rule(
    command: str,
    rules: tuple[tuple[str, str], ...],
) -> PermissionDecision | None:
    """匹配完整命令；同一命令的 deny 优先于 allow。"""
    matched_allow = False

    for effect, rule_command in rules:
        if effect not in {"allow", "deny"}:
            raise ValueError(f"不支持的 Bash 规则结果: {effect}")

        if type(rule_command) is not str or not rule_command:
            raise ValueError("Bash 规则命令必须是非空字符串")

        if command != rule_command:
            continue

        if effect == "deny":
            return PermissionDecision(
                effect="deny",
                reason="匹配用户 Bash 拒绝规则",
            )

        matched_allow = True

    if matched_allow:
        return PermissionDecision(
            effect="allow",
            reason="匹配用户 Bash 允许规则",
        )

    return None


def validate_bash_rules(
    rules: tuple[tuple[str, str], ...],
) -> None:
    """检查整份 Bash 规则配置；错误时阻止使用该配置。"""
    for index, rule in enumerate(rules, start=1):
        if not isinstance(rule, (tuple, list)) or len(rule) != 2:
            raise ValueError(f"第 {index} 条 Bash 规则必须包含结果和命令")

        effect, rule_command = rule
        if effect not in ("allow", "deny"):
            raise ValueError(f"第 {index} 条 Bash 规则的结果无效：{effect}")

        if type(rule_command) is not str or not rule_command.strip():
            raise ValueError(f"第 {index} 条 Bash 规则的命令必须是非空字符串")


def decide_bash_permission(
    command: str,
    rules: tuple[tuple[str, str], ...],
) -> PermissionDecision:
    """按危险检测、用户规则、默认询问的顺序判断。"""
    decision = check_bash_command(command)

    # 危险命令及无效命令不能被用户规则放行。
    if decision.effect == "deny":
        return decision

    validate_bash_rules(rules)
    matched = match_bash_rule(command, rules)

    if matched is not None:
        return matched

    # check_bash_command 对未命中的有效命令返回 ask。
    return decision


ApprovalCallback = Callable[
    [str, dict[str, object], str],
    bool,
]
