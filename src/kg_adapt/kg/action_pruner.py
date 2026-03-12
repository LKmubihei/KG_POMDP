from __future__ import annotations
import logging
from typing import Any, Dict, List, Set
from kg_adapt.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

__all__ = ["KGActionPruner"]


class KGActionPruner:
    """Prunes action space using KG structural constraints.

    Role: KG as Action Pruning — eliminates physically impossible or
    irrelevant actions based on KG topology and relation weights.
    """

    # Minimum edge weight to consider an action reachable
    REACHABILITY_THRESHOLD = 0.1

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg

    def prune(self, candidate_actions: List[Dict[str, Any]],
              current_state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Filter candidate actions to those feasible given KG state.

        Args:
            candidate_actions: List of action dicts with at least {"action": str, "object": str}
            current_state: Current observed state dict

        Returns:
            Subset of candidate_actions that pass KG feasibility checks
        """
        pruned = []
        for action in candidate_actions:
            if self._is_feasible(action, current_state):
                pruned.append(action)
            else:
                logger.debug("Pruned action %s — KG infeasible", action)

        if not pruned:
            logger.warning("All actions pruned — returning full set as fallback")
            return candidate_actions

        return pruned

    def _is_feasible(self, action: Dict[str, Any],
                     current_state: Dict[str, Any]) -> bool:
        """Check if action is feasible given KG constraints."""
        obj_id = action.get("object")
        if obj_id is None:
            return True  # no object constraint

        # Check object exists in KG
        node = self.kg.get_node(obj_id)
        if node is None:
            return True  # unknown object — don't prune speculatively

        # Check reachability: object must have at least one edge with weight > threshold
        edges = self.kg.get_edges(obj_id)
        if not edges:
            return True  # isolated node — no constraint

        max_weight = max(e.weight for e in edges)
        return max_weight >= self.REACHABILITY_THRESHOLD

    def get_reachable_objects(self, relation: str = "near") -> Set[str]:
        """Return set of object IDs reachable via given relation."""
        reachable: Set[str] = set()
        for key, edge in self.kg._edges.items():
            if edge.relation == relation and edge.weight >= self.REACHABILITY_THRESHOLD:
                reachable.add(edge.src)
                reachable.add(edge.dst)
        return reachable
