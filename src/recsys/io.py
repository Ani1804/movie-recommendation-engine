"""Small helpers for reading and writing artifacts and reports."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o: Any) -> Any:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=default))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
