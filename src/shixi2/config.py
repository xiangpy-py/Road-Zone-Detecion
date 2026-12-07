"""配置加载：类别、桌面默认阈值、检测方案。

图形界面 worker 与终端 CLI 共用这一份实现，保证模型路径、可用性判断和
默认阈值只有一处来源。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import yaml

from .drawing import COLORS

DEFAULT_MAX_DET = 300
DEFAULT_CONF = 0.25

Log = Callable[[str], None]


class ConfigError(Exception):
    """配置文件缺失或格式不合法。"""


def _noop(_: str) -> None:
    pass


def load_classes(path: Path) -> list[dict]:
    if not path.is_file():
        raise ConfigError(f"类别配置不存在：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = raw.get("classes") if isinstance(raw, dict) else raw
    if not items:
        raise ConfigError(f"类别配置为空：{path}")
    classes = []
    for index, item in enumerate(items):
        class_id = int(item.get("id", index))
        classes.append({
            "id": class_id,
            "name": str(item.get("name", index)),
            "name_zh": str(item.get("name_zh") or item.get("name") or index),
            "color": COLORS[class_id % len(COLORS)],
        })
    return classes


def load_app_defaults(path: Path, log: Log | None = None) -> dict:
    """桌面端默认阈值来自 frozen.yaml；缺失或损坏时回退到保守值。"""
    log = log or _noop
    defaults = {"conf_whole": DEFAULT_CONF, "conf_tiled": DEFAULT_CONF,
                "max_det": DEFAULT_MAX_DET, "source": "fallback"}
    if not path.is_file():
        log(f"未找到 {path.name}，默认阈值回退为 {DEFAULT_CONF}/{DEFAULT_CONF}，"
            f"max_det={DEFAULT_MAX_DET}")
        return defaults
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        inference = raw.get("inference") or {}
        defaults.update({
            "conf_whole": float(inference.get("conf_app_whole", defaults["conf_whole"])),
            "conf_tiled": float(inference.get("conf_app_tiled", defaults["conf_tiled"])),
            "max_det": int(inference.get("max_det", defaults["max_det"])),
            "source": path.name,
        })
        log(f"默认阈值来自 {path.name}：整图 {defaults['conf_whole']}，"
            f"分块 {defaults['conf_tiled']}，max_det {defaults['max_det']}")
    except Exception as exc:  # noqa: BLE001 - 配置损坏时退回默认值，不阻止启动
        log(f"读取 {path.name} 失败，回退默认阈值：{exc}")
    return defaults


def load_schemes(path: Path, defaults: dict, root: Path | None = None) -> dict[str, dict]:
    if not path.is_file():
        raise ConfigError(f"方案配置不存在：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} 顶层必须是 mapping（键为方案名），"
                          f"当前是 {type(raw).__name__}")
    schemes: dict[str, dict] = {}
    root = root or path.parent.parent
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        model = str(value.get("model") or "")
        if not model:
            continue
        model_path = Path(model)
        if not model_path.is_absolute():
            model_path = root / model_path
        tile = value.get("tile")
        tile_size = int(tile) if tile else None
        default_conf = defaults["conf_tiled"] if tile_size else defaults["conf_whole"]
        schemes[str(key)] = {
            "key": str(key),
            "label": str(value.get("label") or key),
            "arch": str(value.get("arch") or ""),
            "note": str(value.get("note") or ""),
            "model": model,
            "model_abs": str(model_path),
            "imgsz": int(value.get("imgsz") or 640),
            "tile": tile_size,
            "overlap": float(value.get("overlap", 0.2)),
            "full_pass": bool(value.get("full_pass", False)),
            "nms_iou": float(value.get("nms_iou", 0.7)),
            "conf": float(value.get("conf", default_conf)),
            "max_det": int(value.get("max_det", defaults["max_det"])),
            "available": model_path.is_file(),
            "reason": None if model_path.is_file() else f"模型文件不存在：{model}",
        }
    if not schemes:
        raise ConfigError(f"{path} 里没有可用方案：需要 mapping 格式，"
                          f"键为方案名，每项至少包含 model 和 imgsz")
    return schemes
