"""Shared file and hashing helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from coforobo.types import JsonObject


def digest(path: Path) -> str:
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path: Path, data: JsonObject) -> None:
    with Path(path).open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False, ensure_ascii=False)


def load(path: Path) -> JsonObject:
    return json.loads(Path(path).read_text())
