from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict

__all__ = ["Observation"]


@dataclass
class Observation:
    """Observation returned by environment after action execution."""

    success: bool
    state: Dict[str, Any]  # predicate -> list of (src, dst) tuples
    metadata: Dict[str, Any] = field(default_factory=dict)
