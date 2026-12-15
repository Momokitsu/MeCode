"""共用本地存储操作。写入者负责验证目标路径和权限。"""

import json
import os
import tempfile
from pathlib import Path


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
