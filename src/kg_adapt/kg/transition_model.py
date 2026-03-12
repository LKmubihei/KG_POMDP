from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple
from kg_adapt.kg.graph import KnowledgeGraph, KGEdge

logger = logging.getLogger(__name__)

__all__ = ["KGTransitionModel"]


class KGTransitionModel:
    """Constrains POMDP transition probabilities using KG structure.

    Role: KG as Transition Constraints — uses KG relation weights and
    hard constraints to bound T(s'|s,a) probabilities.
    """

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg

    def constrain(self, action: Dict[str, Any],
                  from_state: str, to_state: str) -> float:
        """Return KG-constrained transition probability T(to_state | from_state, action).

        Args:
            action: Action dict with at least {"action": str}
            from_state: Source state identifier
            to_state: Target state identifier

        Returns:
            Probability in [0, 1]. 0.0 means KG hard-blocks this transition.
        """
        action_type = action.get("action", "")
        obj_id = action.get("object")

        # Hard block: if object doesn't exist in KG, transition is impossible
        if obj_id and self.kg.get_node(obj_id) is None:
            return 0.0

        # Check if there's a KG edge supporting this transition
        if obj_id:
            edges = self.kg.get_edges(obj_id)
            if edges:
                # Use max edge weight as upper bound on transition probability
                max_weight = max(e.weight for e in edges)
                return min(1.0, max_weight)

        # Default: no KG constraint, return 1.0 (unconstrained)
        return 1.0

    def get_successor_states(self, action: Dict[str, Any],
                              current_state: str) -> List[Tuple[str, float]]:
        """Return list of (successor_state, probability) pairs.

        Args:
            action: Action dict
            current_state: Current state identifier

        Returns:
            List of (state_id, probability) tuples, normalized to sum <= 1.0
        """
        obj_id = action.get("object")
        if obj_id is None:
            return [(current_state, 1.0)]

        edges = self.kg.get_edges(obj_id)
        if not edges:
            return [(current_state, 1.0)]

        total = sum(e.weight for e in edges)
        if total == 0.0:
            return [(current_state, 1.0)]

        return [(e.dst, e.weight / total) for e in edges]
