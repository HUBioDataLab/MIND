"""The record a pretraining run leaves when its stop rule (``core.convergence_stopping``) ended it.

Plain Python, so that drivers (``core.scaling``) can read it without importing the trainer stack.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

STOP_RECORD_NAME = "convergence_stop.json"
STOP_REASONS = ("convergence", "max_epochs")


def read_stop_record(directory) -> Optional[dict]:
    """The stop record of a training directory (None: none written); a malformed record raises ValueError."""
    path = Path(directory) / STOP_RECORD_NAME
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
        if (record["reason"] not in STOP_REASONS or type(record["completed_epochs"]) is not int
                or type(record["global_step"]) is not int or record["completed_epochs"] < 1):
            raise ValueError("reason, completed_epochs or global_step invalid")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{path} is not a valid stop record: {type(exc).__name__}: {exc}") from exc
    return record


def write_stop_record(directory, record: dict) -> Path:
    path = Path(directory) / STOP_RECORD_NAME
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    os.replace(partial, path)
    return path
