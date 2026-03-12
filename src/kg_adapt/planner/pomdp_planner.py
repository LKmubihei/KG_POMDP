from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

__all__ = ["BeliefState", "POMDPPlanner"]


@dataclass
class BeliefState:
    """Particle-based belief state over possible world states."""

    particles: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        total = sum(self.particles.values())
        if total > 0:
            self.particles = {k: v / total for k, v in self.particles.items()}

    def update(self, action: Any, observation: Dict[str, Any]) -> "BeliefState":
        """Bayesian belief update given action and observation (stub)."""
        return BeliefState(particles=dict(self.particles))

    def most_likely(self) -> str:
        """Return the most probable world state."""
        return max(self.particles, key=self.particles.__getitem__)

    def is_converged(self, threshold: float = 0.9) -> bool:
        """Return True if belief is concentrated above threshold."""
        return max(self.particles.values(), default=0.0) >= threshold


class POMDPPlanner:
    """Wrapper around POMDPPlanners library for POMDP solving."""

    def __init__(self) -> None:
        pass

    def build(self, step: Any, kg: Any) -> "POMDPPlanner":
        """Configure planner for a given uncertain step using KG."""
        return self

    def solve(self, belief: BeliefState) -> Callable:
        """Solve POMDP from current belief and return policy."""
        def stub_policy(b: BeliefState) -> str:
            return "observe"

        return stub_policy
