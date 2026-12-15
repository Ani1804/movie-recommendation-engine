"""Frozen config loaded from config.yaml."""
from __future__ import annotations

import os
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
        raw = yaml.safe_load(f)
    if "RECSYS_DEV" in os.environ:  # lets a full run be launched without editing config.yaml
        raw["dev_mode"] = os.environ["RECSYS_DEV"] == "1"
    return Config(raw)


def dataset_name(cfg: Config) -> str:
    return "ml-latest-small" if cfg.dev else "ml-25m"


def data_dir(cfg: Config, kind: str) -> Path:
    """Per-dataset subfolder under interim/processed/artifacts so dev and full runs never mix."""
    p = cfg.path(kind) / dataset_name(cfg)
    p.mkdir(parents=True, exist_ok=True)
    return p


def report_dir(cfg: Config) -> Path:
    """Committed reports come from the full run; dev runs write to the gitignored reports/dev."""
    p = cfg.path("reports") / ("dev" if cfg.dev else "")
    (p / "figures").mkdir(parents=True, exist_ok=True)
    (p / "metrics").mkdir(parents=True, exist_ok=True)
    return p
