"""启动配置、工作区和受信任的本地数据。子任务不改变进程 cwd。"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import tomllib
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from config import MODEL_NAME, DEEPSEEK_BASE_URL, BASH_PERMISSION_RULES
from permissions import validate_bash_rules


def atomic_write(path: Path, data: bytes, *, expected=..., token=None) -> None:
    """同目录写临时文件。替换前再次比较内容，缩短检查与提交之间的间隔。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix=".mecode-") as f:
            temp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            temp.chmod(path.stat().st_mode & 0o777)
        if token:
            token.raise_if_cancelled()
        if expected is not ... and snapshot(path) != expected:
            raise ValueError("文件已被其他程序修改，请重新读取")
        if expected is None:
            # 创建文件不能覆盖刚刚出现的同名目标。
            os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


def snapshot(path: Path) -> bytes | None:
    try:
        with path.open("rb") as f:
            raw = f.read(8 * 1024 * 1024 + 1)
    except FileNotFoundError:
        return None
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("文件超过 8 MiB 安全编辑上限")
    return raw


def save_json(path: Path, value: object) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def redact(text: str) -> str:
    """屏蔽已知凭据及常见赋值，过滤终端控制字符。"""
    for name, value in os.environ.items():
        if len(value) >= 6 and re.search(r"KEY|SECRET|PASSWORD|TOKEN", name, re.I):
            text = text.replace(value, "[已隐藏]")
    text = re.sub(r"(?i)\b(sk-[\w-]{8,}|gh[pousr]_\w+|bearer\s+[\w./+=-]+)", "[已隐藏]", text)
    text = re.sub(r'''(?i)(\b(?:(?:[\w-]*api[_-]?key|password|access[_-]?token|auth[_-]?token|secret|token))["']?\s*[:=]\s*["']?)[^\s"'&,}]+''',
                  r"\1[已隐藏]", text)
    text = re.sub(r"(?s)-----BEGIN [^-]*PRIVATE KEY-----.*?(?:-----END [^-]*PRIVATE KEY-----|$)", "[已隐藏]", text)
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", "", text.replace("\r\n", "\n"))


def clean_env() -> dict[str, str]:
    """Bash、Git、Hook 只继承必要环境，防止传入密钥和启动脚本。"""
    names = {"SYSTEMROOT", "WINDIR", "COMSPEC", "HOME", "USERPROFILE", "PATH", "PATHEXT",
             "TEMP", "TMP", "TMPDIR", "LANG", "LOCALAPPDATA", "APPDATA", "PROGRAMFILES"}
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


@dataclass
class Settings:
    """项目只能调整工作参数，不能重定向模型凭据或增加自动授权。"""
    root: Path
    home: Path
    model: str = MODEL_NAME
    protocol: str = "openai"
    base_url: str = DEEPSEEK_BASE_URL
    window: int = 65536
    reserve: int = 4096
    timeout: float = 45
    result_chars: int = 12000
    workers: int = 3
    requests: int = 30
    tokens: int = 250000
    input_price: float = 0
    output_price: float = 0
    cache_price: float | None = None
    thinking: bool = True
    rules: tuple = BASH_PERMISSION_RULES
    hooks: list = field(default_factory=list)
    servers: dict = field(default_factory=dict)

    @property
    def data(self) -> Path:
        key = hashlib.sha256(os.fsencode(os.path.normcase(self.root))).hexdigest()[:24]
        return self.home / "projects" / key

    @classmethod
    def read(cls, cwd=".", **options):
        root = Path(cwd).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("工作目录必须是目录")
        home = Path(os.getenv("MECODE_HOME") or Path.home() / ".mecode").expanduser().resolve()
        if home == root:
            raise ValueError("工作区不能直接使用用户数据目录")
        cfg = cls(root, home)
        for project, path in enumerate((home / "config.toml", root / ".mecode" / "config.toml")):
            if not path.is_file() or (project and path == home / "config.toml"):
                continue
            if project and not path.resolve().is_relative_to(root):
                raise ValueError("项目配置越界")
            raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
            rules = raw.pop("bash_rules", [])
            validate_bash_rules(rules)
            if project and any(effect != "deny" for effect, _ in rules):
                raise ValueError("项目只能添加 deny 规则")
            cfg.rules += tuple(map(tuple, rules))
            hooks, servers = raw.pop("hooks", []), raw.pop("mcp", {})
            if not isinstance(hooks, list) or not all(isinstance(h, dict) for h in hooks):
                raise ValueError("hooks 需要 TOML 表数组")
            if not isinstance(servers, dict) or not all(isinstance(v, dict) for v in servers.values()):
                raise ValueError("mcp 需要按服务名配置")
            cfg.hooks.extend(hooks)
            for name, item in servers.items():
                if name in cfg.servers or project and {"env", "env_from_host", "bearer_env"} & item.keys():
                    raise ValueError("服务重名或项目试图指定环境变量")
                cfg.servers[name] = item
            allowed = {"model", "window", "reserve", "result_chars", "thinking"}
            if not project:
                allowed.update({"protocol", "base_url", "timeout", "workers", "requests", "tokens",
                                "input_price", "cache_price", "output_price"})
            for name, value in raw.items():
                if name not in allowed:
                    raise ValueError(f"不允许的配置 {name}")
                setattr(cfg, name, value)
        for name in ("model", "protocol", "base_url"):
            setattr(cfg, name, options.get(name) or os.getenv("MECODE_" + name.upper()) or getattr(cfg, name))
        endpoint(cfg.base_url)
        if cfg.protocol not in ("openai", "anthropic") or not isinstance(cfg.model, str) or not cfg.model.strip():
            raise ValueError("模型或协议无效")
        for name in ("window", "reserve", "result_chars", "workers", "requests", "tokens"):
            if type(getattr(cfg, name)) is not int or getattr(cfg, name) <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if not (1024 < cfg.reserve < cfg.window and 512 <= cfg.result_chars <= 100000 and cfg.workers <= 16):
            raise ValueError("输出预留、工具结果上限或并发配置无效")
        for value in (cfg.input_price, cfg.output_price, cfg.cache_price, cfg.timeout):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError("价格或时间无效")
        if type(cfg.thinking) is not bool or not 0 < cfg.timeout <= 600:
            raise ValueError("思考开关或超时无效")
        return cfg
