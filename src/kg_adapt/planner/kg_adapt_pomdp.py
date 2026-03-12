"""KGAdaptPOMDP: DiscreteActionsEnvironment wrapper around a KnowledgeGraph.

Maps KG nodes to POMDP states, KG edge weights to transition probabilities,
and node certainty to observation probabilities.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

# Inject POMDPPlanners from the local vendored copy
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

from kg_adapt.kg.graph import KnowledgeGraph

__all__ = ["KGAdaptPOMDP"]

_OBS_FOUND = "found"
_OBS_NOT_FOUND = "not_found"
_OBS_NONE = "none"


class _KGTransition(StateTransitionModel):
    """State transition model backed by KG edge weights.

    - ``observe`` action: agent stays in the same state (identity transition).
    - Any other action: transitions to a KG neighbour weighted by edge weight,
      or stays in place if no outgoing edges exist.
    """

    def __init__(self, state: str, action: str, kg: KnowledgeGraph) -> None:
        super().__init__(state=state, action=action)
        self._kg = kg

    def sample(self, n_samples: int = 1) -> List[str]:
        if self.action == "observe":
            return [self.state] * n_samples

        edges = self._kg.get_edges(self.state)
        if not edges:
            return [self.state] * n_samples

        neighbours = [e.dst for e in edges]
        weights = np.array([e.weight for e in edges], dtype=float)
        total = weights.sum()
        if total == 0.0:
            # All edges have zero weight — fall back to uniform over neighbours
            weights = np.ones(len(neighbours), dtype=float) / len(neighbours)
        else:
            weights /= total
        indices = np.random.choice(len(neighbours), size=n_samples, p=weights)
        return [neighbours[i] for i in indices]


class _KGObservation(ObservationModel):
    """Observation model backed by KG node certainty.

    - ``observe`` action: always returns ``"none"`` (no information gained).
    - Any other action: returns ``"found"`` with probability equal to the
      node's certainty, ``"not_found"`` otherwise.
    """

    def __init__(self, next_state: str, action: str, kg: KnowledgeGraph) -> None:
        super().__init__(next_state=next_state, action=action)
        self._kg = kg

    def sample(self, n_samples: int = 1) -> List[str]:
        if self.action == "observe":
            return [_OBS_NONE] * n_samples

        node = self._kg.get_node(self.next_state)
        certainty = node.certainty if node is not None else 0.5
        probs = np.array([certainty, 1.0 - certainty])
        choices = [_OBS_FOUND, _OBS_NOT_FOUND]
        indices = np.random.choice(2, size=n_samples, p=probs)
        return [choices[i] for i in indices]

    def probability(self, values: List[Any]) -> np.ndarray:
        """Return observation probability for each value in *values*."""
        node = self._kg.get_node(self.next_state)
        certainty = node.certainty if node is not None else 0.5
        prob_map = {
            _OBS_FOUND: certainty if self.action != "observe" else 0.0,
            _OBS_NOT_FOUND: (1.0 - certainty) if self.action != "observe" else 0.0,
            _OBS_NONE: 1.0 if self.action == "observe" else 0.0,
        }
        return np.array([prob_map.get(v, 0.0) for v in values], dtype=float)


class KGAdaptPOMDP(DiscreteActionsEnvironment):
    """POMDP environment that wraps a KnowledgeGraph for adaptive task planning.

    States are KG node IDs (strings). Actions are the supplied
    ``candidate_actions`` list. Observations are one of
    ``{"found", "not_found", "none"}``.

    Args:
        kg: The knowledge graph providing world-model structure.
        candidate_actions: List of action names available to the planner.
        discount_factor: POMDP discount factor. Defaults to 0.95.
    """

    def __init__(
        self,
        kg: KnowledgeGraph,
        candidate_actions: List[str],
        discount_factor: float = 0.95,
        goal_state: Optional[str] = None,
    ) -> None:
        self._kg = kg
        self._candidate_actions = list(candidate_actions)
        self._goal_state = goal_state
        super().__init__(
            discount_factor=discount_factor,
            name="KGAdaptPOMDP",
            space_info=SpaceInfo(
                action_space=SpaceType.DISCRETE,
                observation_space=SpaceType.DISCRETE,
            ),
        )

    # ------------------------------------------------------------------
    # Abstract method implementations
    # ------------------------------------------------------------------

    def state_transition_model(self, state: Any, action: Any) -> StateTransitionModel:
        return _KGTransition(state=state, action=action, kg=self._kg)

    def observation_model(self, next_state: Any, action: Any) -> ObservationModel:
        return _KGObservation(next_state=next_state, action=action, kg=self._kg)

    def reward(self, state: Any, action: Any) -> float:
        """Simple reward: +10 for successful pick-up of a high-certainty node, -1 otherwise."""
        node = self._kg.get_node(state)
        if action != "observe" and node is not None and node.certainty >= 0.8:
            return 10.0 * node.certainty
        return -1.0

    def is_terminal(self, state: Any) -> bool:
        if self._goal_state is None:
            return False
        return str(state) == self._goal_state

    def initial_state_dist(self) -> DiscreteDistribution:
        nodes = self._kg.get_all_nodes()
        if not nodes:
            return DiscreteDistribution(values=["unknown"], probabilities=[1.0])
        ids = [n.id for n in nodes]
        weights = np.array([n.certainty for n in nodes], dtype=float)
        total = weights.sum()
        if total == 0.0:
            weights = np.ones(len(nodes), dtype=float) / len(nodes)
        else:
            weights /= total
        return DiscreteDistribution(values=ids, probs=weights)

    def initial_observation_dist(self) -> DiscreteDistribution:
        # Uniform prior over all possible observations
        obs = [_OBS_FOUND, _OBS_NOT_FOUND, _OBS_NONE]
        probs = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
        return DiscreteDistribution(values=obs, probs=probs)

    def get_actions(self) -> List[str]:
        return list(self._candidate_actions)

    def is_equal_observation(self, observation1: Any, observation2: Any) -> bool:
        return observation1 == observation2
