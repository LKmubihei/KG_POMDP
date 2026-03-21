from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from kg_adapt.kg.graph import KGEdge, KnowledgeGraph
from kg_adapt.planner.task_graph import TaskStep
from kg_adapt.tagger.human_schema import HumanSchema

__all__ = ["RouteDecision", "CertaintyRouter"]


@dataclass
class RouteDecision:
    """Routing decision for one task step."""

    mode: Literal["direct", "search"]
    object_id: Optional[str]
    relation: Optional[str]
    best_edge: Optional[KGEdge] = None
    best_score: float = 0.0
    second_score: float = 0.0
    margin: float = 0.0
    reason: str = ""


class CertaintyRouter:
    """Route each step to direct execution or search using persistent KG memory."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        schema: HumanSchema,
        direct_score_threshold: float = 0.8,
        direct_margin_threshold: float = 0.15,
    ) -> None:
        self.kg = kg
        self.schema = schema
        self.direct_score_threshold = direct_score_threshold
        self.direct_margin_threshold = direct_margin_threshold

    def decide(self, step: TaskStep) -> RouteDecision:
        if step.route_policy == "direct":
            obj_id, relation = self._extract_target(step)
            best_edge, best_score = self.kg.best_location(obj_id) if obj_id else (None, 0.0)
            return RouteDecision(
                mode="direct",
                object_id=obj_id,
                relation=relation,
                best_edge=best_edge,
                best_score=best_score,
                reason="forced_direct",
            )

        if step.route_policy == "search":
            obj_id, relation = self._extract_target(step)
            best_edge, best_score = self.kg.best_location(obj_id) if obj_id else (None, 0.0)
            return RouteDecision(
                mode="search",
                object_id=obj_id,
                relation=relation,
                best_edge=best_edge,
                best_score=best_score,
                reason="forced_search",
            )

        obj_id, relation = self._extract_target(step)
        if obj_id is None:
            return RouteDecision(mode="search", object_id=None, relation=relation, reason="no_target")

        if obj_id.startswith("?"):
            return RouteDecision(mode="search", object_id=obj_id, relation=relation, reason="placeholder")

        if not self.schema.is_candidate(step.tag.name):
            return RouteDecision(mode="search", object_id=obj_id, relation=relation, reason="always_uncertain")

        candidates = self.kg.candidate_locations(obj_id)
        if not candidates:
            return RouteDecision(mode="search", object_id=obj_id, relation=relation, reason="no_memory")

        best_edge, best_score = candidates[0]
        second_score = candidates[1][1] if len(candidates) > 1 else 0.0
        margin = best_score - second_score
        direct_ok = (
            best_score >= self.direct_score_threshold
            and margin >= self.direct_margin_threshold
        )
        return RouteDecision(
            mode="direct" if direct_ok else "search",
            object_id=obj_id,
            relation=relation,
            best_edge=best_edge,
            best_score=best_score,
            second_score=second_score,
            margin=margin,
            reason=self._reason(best_score, margin),
        )

    def _extract_target(self, step: TaskStep) -> tuple[Optional[str], Optional[str]]:
        if not step.goal_conditions:
            return None, None
        goal = step.goal_conditions[0]
        if "(" not in goal:
            return None, goal.strip()
        relation = goal.split("(", 1)[0].strip()
        inner = goal.split("(", 1)[1].rstrip(")")
        args = [part.strip() for part in inner.split(",") if part.strip()]
        return (args[0] if args else None), relation

    def _reason(self, best_score: float, margin: float) -> str:
        if best_score < self.direct_score_threshold:
            return "low_confidence_memory"
        if margin < self.direct_margin_threshold:
            return "ambiguous_memory"
        return "confident_memory"
