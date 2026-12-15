"""Shared type aliases for Coforobo records and arrays."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

Array: TypeAlias = np.ndarray
Transform: TypeAlias = np.ndarray
ContactPair: TypeAlias = tuple[float, float]
PoseMap: TypeAlias = dict[str, np.ndarray]
PathMap: TypeAlias = dict[str, "JsonValue"]
JsonValue: TypeAlias = Any
JsonObject: TypeAlias = dict[str, JsonValue]
Trace: TypeAlias = Mapping[str, Any]
PathLike: TypeAlias = str | Path
