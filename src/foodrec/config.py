"""Configuration loading. All paths in configs/config.yaml are resolved relative to the repo root."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Window:
    name: str
    history_end: int
    target_start: int
    target_end: int


class Config:
    def __init__(self, raw: dict[str, Any]):
        self.raw = raw

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else REPO_ROOT / p

    def window(self, name: str) -> Window:
        w = self.raw["data"]["windows"][name]
        return Window(name, int(w["history_end"]), int(w["target_start"]), int(w["target_end"]))


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> Config:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
