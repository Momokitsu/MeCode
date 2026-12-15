"""过滤敏感数据、构造子进程环境并校验服务地址。"""

import os
import re
from urllib.parse import urlsplit


def _credentials() -> tuple[str, ...]:
    """每次处理整份请求时取一次快照，不在进程级缓存环境凭据。"""
    return tuple(
        v
        for k, v in os.environ.items()
        if len(v) >= 6 and re.search(r"KEY|SECRET|PASSWORD|TOKEN", k, re.I)
    )


def redact(text: str) -> str:
    """屏蔽已知凭据及常见赋值，过滤终端控制字符。"""
    return _redact(text, _credentials())


def _redact(text: str, credentials: tuple[str, ...]) -> str:
    for value in credentials:
        text = text.replace(value, "[已隐藏]")
    text = re.sub(r"(?i)\b(sk-[\w-]{8,}|gh[pousr]_\w+|bearer\s+[\w./+=-]+)", "[已隐藏]", text)
    text = re.sub(
        r"""(?i)(\b(?:(?:[\w-]*api[_-]?key|password|access[_-]?token|auth[_-]?token|secret|token))["']?\s*[:=]\s*["']?)[^\s"'&,}]+""",
        r"\1[已隐藏]",
        text,
    )
    text = re.sub(
        r"(?s)-----BEGIN [^-]*PRIVATE KEY-----.*?(?:-----END [^-]*PRIVATE KEY-----|$)",
        "[已隐藏]",
        text,
    )
    return re.sub(
        r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", "", text.replace("\r\n", "\n")
    )


def clean_env() -> dict[str, str]:
    """Bash、Git、Hook 只继承必要环境，防止传入密钥和启动脚本。"""
    names = {
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "HOME",
        "USERPROFILE",
        "PATH",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "LOCALAPPDATA",
        "APPDATA",
        "PROGRAMFILES",
    }
    return {k: v for k, v in os.environ.items() if k.upper() in names}


def endpoint(url: str) -> str:
    if not isinstance(url, str):
        raise ValueError("服务地址必须是字符串")
    parsed = urlsplit(url)
    if not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
        raise ValueError("服务地址无效，不能内嵌认证信息或查询参数")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "::1", "localhost"}
    ):
        raise ValueError("非本机服务必须使用 HTTPS")
    return url


def clean(value):
    """递归生成脱敏副本，保留原始对象与协议字段顺序。"""
    credentials = _credentials()

    def visit(item):
        if isinstance(item, str):
            return _redact(item, credentials)
        if isinstance(item, list):
            return [visit(v) for v in item]
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                if isinstance(child, str) and re.fullmatch(
                    r"api[_-]?key|password|secret|access_token|authorization", key, re.I
                ):
                    result[key] = "[已隐藏]"
                else:
                    result[key] = visit(child)
            return result
        return item

    return visit(value)
