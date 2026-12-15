"""Frozen config loaded from config.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def seed(self) -> int:
        return int(self.raw["random_state"])

    @property
    def dev(self) -> bool:
        return bool(self.raw["dev_mode"])

    def path(self, name: str) -> Path:
        p = ROOT / self.raw["paths"][name]
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: str | Path | None = None) -> Config:
    with open(path or ROOT / "config.yaml") as f:
        return Config(yaml.safe_load(f))
