from __future__ import annotations
import logging
from typing import Dict, List, Optional
from kg_adapt.kg.graph import KnowledgeGraph, KGEdge

logger = logging.getLogger(__name__)

__all__ = ["KGBeliefPrior"]


class KGBeliefPrior:
    """Derives initial belief distributions from KG edge weights.

    Role: KG as Belief Prior — converts KG relation weights into
    probability distributions over possible world states.
    """

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg

    def get_prior(self, object_id: str, relation: str) -> Dict[str, float]:
        """Return normalized probability distribution over possible locations/states.

        For each edge (object_id, dst, relation), weight becomes probability.
        Returns uniform distribution if no edges found.

        Args:
            object_id: Source node ID (e.g. "cup_01")
            relation: Relation type (e.g. "on", "in", "near")

        Returns:
            Dict mapping destination node IDs to probabilities summing to 1.0
        """
        edges = [
            e for e in self.kg.get_edges(object_id)
            if e.relation == relation
        ]

        if not edges:
            logger.debug("No edges for (%s, %s) — returning empty prior", object_id, relation)
            return {}

        total = sum(e.weight for e in edges)
        if total == 0.0:
            # Uniform fallback
            n = len(edges)
            return {e.dst: 1.0 / n for e in edges}

        return {e.dst: e.weight / total for e in edges}

    def get_state_prior(self, predicate: str, instances: List[str]) -> Dict[str, float]:
        """Return prior over boolean state values for a predicate.

        Args:
            predicate: State predicate (e.g. "open", "clean")
            instances: List of object IDs to check

        Returns:
            Dict mapping instance IDs to probability of predicate being True
        """
        result: Dict[str, float] = {}
        for obj_id in instances:
            node = self.kg.get_node(obj_id)
            if node is None:
                result[obj_id] = 0.5  # uniform prior for unknown objects
            else:
                # Use node certainty as proxy for state probability
                result[obj_id] = node.certainty
        return result
