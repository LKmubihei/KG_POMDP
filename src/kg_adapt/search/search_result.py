from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

__all__ = ["SearchResult"]


@dataclass
class SearchResult:
    """Result of one search episode."""

    success: bool
    localized_state: Optional[str] = None
    n_actions: int = 0
    n_recompiles: int = 0
    rooms_visited: int = 0
    plan_time_s: float = 0.0
    final_belief: Dict[str, float] = field(default_factory=dict)
    trace: List[Dict[str, Any]] = field(default_factory=list)
