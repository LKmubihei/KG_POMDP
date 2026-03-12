from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Literal

__all__ = ["PredicateTag"]

DEFAULT_THETA = 0.8  # certainty threshold for D label


@dataclass
class PredicateTag:
    """Certainty tag for a predicate."""

    name: str
    certainty: float  # [0, 1]
    theta: float = DEFAULT_THETA
    source: Literal["human", "llm", "system"] = "llm"
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> Literal["D", "U"]:
        """D = deterministic (PDDL), U = uncertain (POMDP)."""
        return "D" if self.certainty >= self.theta else "U"

    def update(self, alpha: float, beta: float, gamma: float,
               certainty_llm: float, success_rate: float, obs_kl: float) -> None:
        """Update certainty using weighted formula."""
        import math
        obs_score = math.exp(-obs_kl)  # maps [0, inf) -> (0, 1]
        raw = alpha * certainty_llm + beta * success_rate + gamma * obs_score
        self.certainty = max(0.0, min(1.0, raw))
        self.source = "system"
