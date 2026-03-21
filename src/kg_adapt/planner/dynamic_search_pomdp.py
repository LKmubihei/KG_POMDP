from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from kg_adapt.perception.observation_calibrator import ObservationCalibrator
from kg_adapt.planner.dynamic_pomdp_compiler import CompiledPOMDP

_pp_root = Path(__file__).parents[3] / "POMDPPlanners"
if str(_pp_root) not in sys.path:
    sys.path.insert(0, str(_pp_root))

from POMDPPlanners.core.distributions import DiscreteDistribution
from POMDPPlanners.core.environment import (
    DiscreteActionsEnvironment,
    ObservationModel,
    SpaceInfo,
    SpaceType,
    StateTransitionModel,
)

__all__ = ["DynamicSearchPOMDP"]

_CONFIDENCE_BINS = ["none", "very_low", "low", "medium", "high"]


class _IdentityTransition(StateTransitionModel):
    def sample(self, n_samples: int = 1) -> List[str]:
        return [self.state] * n_samples


class _DynamicObservation(ObservationModel):
    def __init__(
        self,
        next_state: str,
        action: str,
        compiled: CompiledPOMDP,
        calibrator: ObservationCalibrator,
    ) -> None:
        super().__init__(next_state=next_state, action=action)
        self._compiled = compiled
        self._calibrator = calibrator

    def probability(self, values: List[Any]) -> np.ndarray:
        action_map = self._compiled.metadata.get("action_map", {})
        action_spec = action_map.get(str(self.action), {})
        visited_state = action_spec.get("state_id", "")
        p_detect = float(action_spec.get("p_detect", self._compiled.metadata.get("camera_coverage", 0.32)))
        action_type = action_spec.get("action_type", "inspect_anchor")
        prob_map = self._calibrator.observation_distribution(
            target_present=(visited_state == str(self.next_state)),
            action_type=action_type,
            detectability=p_detect,
        )
        return np.array([prob_map.get(str(value), 0.0) for value in values], dtype=float)

    def sample(self, n_samples: int = 1) -> List[str]:
        probs = self.probability(_CONFIDENCE_BINS)
        total = probs.sum()
        if total <= 0.0:
            probs = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        else:
            probs = probs / total
        indices = np.random.choice(len(_CONFIDENCE_BINS), size=n_samples, p=probs)
        return [_CONFIDENCE_BINS[idx] for idx in indices]


class DynamicSearchPOMDP(DiscreteActionsEnvironment):
    """Discrete POMDP generated online for residual anchor-level search."""

    def __init__(
        self,
        compiled: CompiledPOMDP,
        calibrator: ObservationCalibrator | None = None,
        discount_factor: float = 0.95,
    ) -> None:
        self._compiled = compiled
        self._calibrator = calibrator or ObservationCalibrator()
        super().__init__(
            discount_factor=discount_factor,
            name="DynamicSearchPOMDP",
            space_info=SpaceInfo(
                action_space=SpaceType.DISCRETE,
                observation_space=SpaceType.DISCRETE,
            ),
        )

    def get_actions(self) -> List[str]:
        return list(self._compiled.action_ids)

    def state_transition_model(self, state: Any, action: Any) -> StateTransitionModel:
        return _IdentityTransition(state=str(state), action=str(action))

    def observation_model(self, next_state: Any, action: Any) -> ObservationModel:
        return _DynamicObservation(
            next_state=str(next_state),
            action=str(action),
            compiled=self._compiled,
            calibrator=self._calibrator,
        )

    def reward(self, state: Any, action: Any) -> float:
        action_map = self._compiled.metadata.get("action_map", {})
        action_spec = action_map.get(str(action), {})
        visited_state = action_spec.get("state_id", "")
        p_detect = float(action_spec.get("p_detect", self._compiled.metadata.get("camera_coverage", 0.32)))
        action_type = action_spec.get("action_type", "inspect_anchor")
        if action_type == "abort_local":
            return 0.0  # neutral exit; better than cycling through depleted anchors
        visit_cost = {
            "inspect_anchor": 0.5,
            "open_container": 0.8,
        }.get(action_type, 1.0)
        revisit_penalty = 0.4 * float(action_spec.get("revisit_count", 0))
        distance_cost = (
            float(self._compiled.metadata.get("distance_cost_scale", 1.0))
            * float(action_spec.get("nav_distance_m", 0.0))
        )
        visit_cost += revisit_penalty + distance_cost
        if visited_state == str(state):
            return p_detect * 100.0 - visit_cost
        return -visit_cost

    def is_terminal(self, state: Any) -> bool:
        return False

    def initial_state_dist(self) -> DiscreteDistribution:
        probs = np.array(
            [self._compiled.initial_belief.get(state_id, 0.0) for state_id in self._compiled.state_ids],
            dtype=float,
        )
        total = probs.sum()
        if total <= 0.0 and self._compiled.state_ids:
            probs = np.ones(len(self._compiled.state_ids), dtype=float) / len(self._compiled.state_ids)
        elif total > 0.0:
            probs = probs / total
        return DiscreteDistribution(values=list(self._compiled.state_ids), probs=probs)

    def initial_observation_dist(self) -> DiscreteDistribution:
        probs = np.ones(len(self._compiled.observation_bins), dtype=float)
        probs /= probs.sum()
        return DiscreteDistribution(values=list(self._compiled.observation_bins), probs=probs)

    def is_equal_observation(self, observation1: Any, observation2: Any) -> bool:
        return observation1 == observation2
