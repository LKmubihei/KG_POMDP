from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from kg_adapt.kg.graph import KnowledgeGraph, KGEdge
from kg_adapt.env.observation import Observation

logger = logging.getLogger(__name__)

__all__ = ["RepairResult", "KGRepairEngine"]


@dataclass
class RepairResult:
    """Result of a KG repair operation."""

    success: bool
    repaired_edges: List[KGEdge] = field(default_factory=list)
    reset_belief: Dict[str, float] = field(default_factory=dict)
    diagnosis: str = ""


class KGRepairEngine:
    """Post-execution KG repair and belief reset.

    Role: KG as Post-execution Repair — diagnoses action failures,
    repairs inconsistent KG edges, and resets belief state.
    """

    def __init__(self, kg: KnowledgeGraph,
                 llm_client: Optional[Any] = None,
                 llm_model: str = "deepseek-v3.2") -> None:
        self.kg = kg
        self.llm_client = llm_client
        self.llm_model = llm_model

    def repair(self, failed_action: Dict[str, Any],
               observation: Observation) -> RepairResult:
        """Diagnose failure and repair KG state."""
        obj_id = failed_action.get("object")

        # Update KG from observation
        self.kg.update(observation)

        # Identify and remove very low-confidence inferred edges
        repaired_edges: List[KGEdge] = []
        if obj_id:
            edges = self.kg.get_edges(obj_id)
            for edge in edges:
                if edge.source == "inferred_llm" and edge.weight < 0.3:
                    key = (edge.src, edge.dst, edge.relation)
                    if key in self.kg._edges:
                        del self.kg._edges[key]
                        if self.kg.graph.has_edge(edge.src, edge.dst):
                            self.kg.graph.remove_edge(edge.src, edge.dst)
                        repaired_edges.append(edge)
                        logger.debug("Removed low-confidence edge %s", key)

        reset_belief = self._compute_reset_belief(obj_id, observation)

        diagnosis = ""
        if self.llm_client is not None:
            diagnosis = self._llm_diagnose(failed_action, observation)

        return RepairResult(
            success=True,
            repaired_edges=repaired_edges,
            reset_belief=reset_belief,
            diagnosis=diagnosis,
        )

    def _compute_reset_belief(self, obj_id: Optional[str],
                               observation: Observation) -> Dict[str, float]:
        """Compute reset belief distribution after repair."""
        if obj_id is None:
            return {}
        edges = self.kg.get_edges(obj_id)
        if not edges:
            return {}
        total = sum(e.weight for e in edges)
        if total == 0.0:
            n = len(edges)
            return {e.dst: 1.0 / n for e in edges}
        return {e.dst: e.weight / total for e in edges}

    def _llm_diagnose(self, failed_action: Dict[str, Any],
                       observation: Observation) -> str:
        """Call LLM to diagnose failure cause."""
        prompt = (
            f"A robot action failed.\n"
            f"Action: {failed_action}\n"
            f"Observation after failure: {observation.state}\n"
            f"In one sentence, what is the most likely cause of failure?"
        )
        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning("LLM diagnosis failed: %s", exc)
            return ""
