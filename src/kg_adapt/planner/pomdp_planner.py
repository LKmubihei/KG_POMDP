from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# Inject POMDPPlanners from the local vendored copy
_pp_root = Path(__file__).parents[3] / "POMDPPlanners"
if str(_pp_root) not in sys.path:
    sys.path.insert(0, str(_pp_root))

from POMDPPlanners.core.belief import WeightedParticleBeliefStateUpdate  # noqa: E402
from POMDPPlanners.planners.mcts_planners.pomcp import POMCP  # noqa: E402

__all__ = ["BeliefState", "POMDPPlanner"]


@dataclass
class BeliefState:
    """Particle-based belief state over possible world states."""

    particles: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        total = sum(self.particles.values())
        if total > 0:
            self.particles = {k: v / total for k, v in self.particles.items()}

    # ------------------------------------------------------------------
    # POMDPPlanners interop
    # ------------------------------------------------------------------

    def to_pp_belief(self) -> WeightedParticleBeliefStateUpdate:
        """Convert to a WeightedParticleBeliefStateUpdate for POMCP."""
        particles = list(self.particles.keys())
        weights = list(self.particles.values())
        return WeightedParticleBeliefStateUpdate(particles=particles, weights=weights)

    @classmethod
    def from_pp_belief(cls, pp: WeightedParticleBeliefStateUpdate) -> "BeliefState":
        """Reconstruct a BeliefState from a WeightedParticleBeliefStateUpdate."""
        weight_sum = float(pp.weights_sum) if pp.weights_sum else 0.0
        if weight_sum == 0.0 or not pp.particles:
            return cls(particles={})
        aggregated: Dict[str, float] = {}
        for state, w in zip(pp.particles, pp.weights):
            aggregated[state] = aggregated.get(state, 0.0) + float(w)
        total = sum(aggregated.values())
        if total > 0:
            aggregated = {k: v / total for k, v in aggregated.items()}
        return cls(particles=aggregated)

    # ------------------------------------------------------------------
    # Belief operations
    # ------------------------------------------------------------------

    def update(
        self,
        action: Any,
        observation: Any,
        pomdp: Optional[Any] = None,
    ) -> "BeliefState":
        """Bayesian belief update given action and observation.

        If *pomdp* is None or particles are empty, returns a copy unchanged.
        Otherwise converts to a pp belief, calls inplace_update for each
        particle, and converts back.
        """
        if pomdp is None or not self.particles:
            return BeliefState(particles=dict(self.particles))

        pp = self.to_pp_belief()
        # Normalise observation to a hashable string for POMDPPlanners
        if isinstance(observation, dict):
            obs_str = observation.get("obs", "none")
        else:
            obs_str = str(observation)
        # Sample a representative state and add it with observation weight
        try:
            sampled_state = pp.sample()
            pp.inplace_update(
                action=str(action),
                observation=obs_str,
                pomdp=pomdp,
                state=sampled_state,
            )
        except (ValueError, RuntimeError, IndexError) as exc:
            logger.warning("Belief update failed (%s); returning copy.", exc)
            return BeliefState(particles=dict(self.particles))

        return BeliefState.from_pp_belief(pp)

    def most_likely(self) -> str:
        """Return the most probable world state."""
        if not self.particles:
            return ""
        return max(self.particles, key=self.particles.__getitem__)

    def is_converged(self, threshold: float = 0.9) -> bool:
        """Return True if belief is concentrated above threshold."""
        return max(self.particles.values(), default=0.0) >= threshold


class POMDPPlanner:
    """Wrapper around POMDPPlanners POMCP for POMDP solving."""

    def __init__(self) -> None:
        pass

    def build(self, step: Any, kg: Any) -> "POMDPPlanner":
        """Configure planner for a given uncertain step using KG."""
        return self

    def solve(
        self,
        belief: BeliefState,
        pomdp: Optional[Any] = None,
        n_simulations: int = 50,
    ) -> Callable:
        """Solve POMDP from current belief and return a policy callable.

        Args:
            belief: Current belief state.
            pomdp: KGAdaptPOMDP environment. If None, returns a stub policy.
            n_simulations: Number of POMCP simulations per action call.

        Returns:
            A callable ``policy(b: BeliefState) -> str`` that returns an action.
        """
        if pomdp is None:
            def stub_policy(b: BeliefState) -> str:
                return "observe"
            return stub_policy

        pomcp = POMCP(
            environment=pomdp,
            discount_factor=pomdp.discount_factor,
            depth=5,
            exploration_constant=1.0,
            name="KGAdaptPOMCP",
            n_simulations=n_simulations,
        )

        def _policy(b: BeliefState) -> str:
            pp_belief = b.to_pp_belief()
            action, _run_data = pomcp.action(pp_belief)
            # POMCP may return a list wrapping the action string
            if isinstance(action, list):
                action = action[0]
            return action

        return _policy
