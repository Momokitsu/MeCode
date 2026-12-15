"""启动配置、工作区和受信任的本地数据。子任务不改变进程 cwd。"""

import hashlib
import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from mecode.config import BASH_PERMISSION_RULES, DEEPSEEK_BASE_URL, MODEL_NAME
from mecode.permissions import validate_bash_rules
from mecode.security import endpoint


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
            cfg._apply_file(raw, project=bool(project))
        for name in ("model", "protocol", "base_url"):
            setattr(
                cfg,
                name,
                options.get(name) or os.getenv("MECODE_" + name.upper()) or getattr(cfg, name),
            )
        cfg.validate()
        return cfg

    def _apply_file(self, raw: dict, *, project: bool) -> None:
        """按来源限制可覆盖的字段。配置文件由 tomllib 新建，可就地拆分。"""
        rules = raw.pop("bash_rules", [])
        validate_bash_rules(rules)
        if project and any(effect != "deny" for effect, _ in rules):
            raise ValueError("项目只能添加 deny 规则")
        self.rules += tuple(map(tuple, rules))
        hooks, servers = raw.pop("hooks", []), raw.pop("mcp", {})
        if not isinstance(hooks, list) or not all(isinstance(h, dict) for h in hooks):
            raise ValueError("hooks 需要 TOML 表数组")
        if not isinstance(servers, dict) or not all(isinstance(v, dict) for v in servers.values()):
            raise ValueError("mcp 需要按服务名配置")
        self.hooks.extend(hooks)
        for name, item in servers.items():
            if (
                name in self.servers
                or project
                and {"env", "env_from_host", "bearer_env"} & item.keys()
            ):
                raise ValueError("服务重名或项目试图指定环境变量")
            self.servers[name] = item
        allowed = {"model", "window", "reserve", "result_chars", "thinking"}
        if not project:
            allowed.update(
                {
                    "protocol",
                    "base_url",
                    "timeout",
                    "workers",
                    "requests",
                    "tokens",
                    "input_price",
                    "cache_price",
                    "output_price",
                }
            )
        for name, value in raw.items():
            if name not in allowed:
                raise ValueError(f"不允许的配置 {name}")
            setattr(self, name, value)

    def validate(self) -> None:
        """在创建模型客户端、线程和外部连接之前统一校验。"""
        endpoint(self.base_url)
        if (
            self.protocol not in ("openai", "anthropic")
            or not isinstance(self.model, str)
            or not self.model.strip()
        ):
            raise ValueError("模型或协议无效")
        for name in ("window", "reserve", "result_chars", "workers", "requests", "tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if not (
            1024 < self.reserve < self.window
            and 512 <= self.result_chars <= 100000
            and self.workers <= 16
        ):
            raise ValueError("输出预留、工具结果上限或并发配置无效")
        for value in (self.input_price, self.output_price, self.cache_price, self.timeout):
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value) or value < 0
            ):
                raise ValueError("价格或时间无效")
        if type(self.thinking) is not bool or not 0 < self.timeout <= 600:
            raise ValueError("思考开关或超时无效")
