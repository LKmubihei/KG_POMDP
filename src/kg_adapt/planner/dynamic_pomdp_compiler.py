from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from kg_adapt.kg.graph import KnowledgeGraph

__all__ = ["SearchContext", "CompiledPOMDP", "DynamicPOMDPCompiler"]

# Epsilon probability mass reserved for the "object not in any KG candidate" state.
_OUT_EPSILON = 0.10


@dataclass
class SearchContext:
    """Context used to compile a target-specific local POMDP online."""

    object_id: str
    object_category: str
    relation: str = "on"
    current_room_id: Optional[str] = None
    open_container_ids: List[str] = field(default_factory=list)
    visible_anchor_ids: List[str] = field(default_factory=list)
    semantic_anchor_prior: Dict[str, float] = field(default_factory=dict)
    visited_room_ids: List[str] = field(default_factory=list)
    visited_anchor_ids: List[str] = field(default_factory=list)
    failed_anchor_ids: List[str] = field(default_factory=list)
    anchor_visit_counts: Dict[str, int] = field(default_factory=dict)
    max_candidate_states: int = 8
    camera_coverage: float = 0.32
    distance_cost_scale: float = 1.0
    max_cumulative_distance_m: Optional[float] = None


@dataclass
class CompiledPOMDP:
    """Concrete POMDP instance compiled from the current KG and search context."""

    level: Literal["anchor"]
    target_object_id: str
    target_category: str
    state_ids: List[str]
    action_ids: List[str]
    observation_bins: List[str]
    initial_belief: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)


class DynamicPOMDPCompiler:
    """Compile a minimal local MOMDP from the current persistent KG state.

    The hidden variable is exclusively *which anchor contains the target object*.
    Room navigation is an execution detail, not a planning decision: going to a
    room produces no direct observation update, so it must not appear as a POMDP
    action.

    Action space
    ~~~~~~~~~~~~
    * ``inspect_anchor::<id>``  — navigate to a receptacle / surface and scan
    * ``open_container::<id>``  — open a container and inspect interior
    * ``abort_local``           — give up local search (object not in KG support)

    State space
    ~~~~~~~~~~~
    * One state per KG candidate anchor (filtered by prior score and past failures)
    * One ``out_of_support`` state (object not in any known anchor)

    The ``out_of_support`` state accumulates probability as anchors are ruled out.
    When POMCP prefers ``abort_local`` (its only useful action for that state),
    the backend terminates the search.
    """

    INSPECT_PREFIX = "inspect_anchor::"
    OPEN_PREFIX = "open_container::"
    ABORT_ACTION = "abort_local"
    OUT_OF_SUPPORT = "out_of_support"

    def compile(
        self,
        kg: KnowledgeGraph,
        ctx: SearchContext,
        env: Any,
    ) -> CompiledPOMDP:
        """Compile an anchor-level local MOMDP from the current KG and context.

        Returns an empty CompiledPOMDP (no states/actions) when the KG has no
        usable candidates for the target object.  The caller (backend) treats this
        as a search failure and stops immediately.
        """
        compiled = self._compile_anchor_level(kg, ctx, env)
        if compiled is not None:
            return compiled
        return CompiledPOMDP(
            level="anchor",
            target_object_id=ctx.object_id,
            target_category=ctx.object_category,
            state_ids=[],
            action_ids=[],
            observation_bins=["none", "very_low", "low", "medium", "high"],
            initial_belief={},
            metadata={"action_map": {}},
        )

    def _compile_anchor_level(
        self,
        kg: KnowledgeGraph,
        ctx: SearchContext,
        env: Any,
    ) -> Optional[CompiledPOMDP]:
        """Compile an anchor-level local MOMDP from current KG candidates."""
        candidates = kg.candidate_locations(ctx.object_id)
        failed = set(ctx.failed_anchor_ids)
        raw_belief: Dict[str, float]
        candidate_states: List[str]
        if candidates:
            filtered = [
                (edge, score)
                for edge, score in candidates
                if edge.dst not in failed and score > 0.05
            ]
            if not filtered:
                return None
            candidate_states = [
                edge.dst for edge, _score in filtered[: ctx.max_candidate_states]
            ]
            raw_belief = {
                edge.dst: score
                for edge, score in filtered[: ctx.max_candidate_states]
            }
        else:
            ranked_anchor_ids = [
                anchor_id
                for anchor_id, score in sorted(
                    ctx.semantic_anchor_prior.items(),
                    key=lambda item: (-item[1], item[0]),
                )
                if score > 0.0 and anchor_id not in failed
            ]
            if not ranked_anchor_ids:
                return None
            candidate_states = ranked_anchor_ids[: ctx.max_candidate_states]
            raw_belief = {
                anchor_id: float(ctx.semantic_anchor_prior.get(anchor_id, 0.0))
                for anchor_id in candidate_states
            }
        normalised = self._normalise(raw_belief)
        if not normalised:
            return None

        # Reserve _OUT_EPSILON for the out_of_support escape state so that the
        # planner can always elect to abort rather than cycle through known-bad
        # anchors indefinitely.
        initial_belief: Dict[str, float] = {
            sid: val * (1.0 - _OUT_EPSILON) for sid, val in normalised.items()
        }
        initial_belief[self.OUT_OF_SUPPORT] = _OUT_EPSILON

        action_map: Dict[str, Dict[str, Any]] = {}
        for state_id in candidate_states:
            node = kg.get_node(state_id)
            if node is None:
                continue
            subtype = node.attributes.get("subtype", "")
            # Skip room nodes — they are not anchor-level search targets.
            # Room navigation is handled by the agent's discovery loop.
            if subtype == "room":
                continue
            category = node.attributes.get("category", "")
            revisit_count = ctx.anchor_visit_counts.get(state_id, 0)
            nav_distance_m = 0.0
            if hasattr(env, "get_nav_distance"):
                distance_val = env.get_nav_distance(state_id)
                if distance_val is not None:
                    nav_distance_m = max(0.0, float(distance_val))
            if category in {
                "Refrigerator", "Drawer", "Cabinet", "Microwave", "Safe", "Fridge",
            }:
                action_id = self.action_for_open(state_id)
                action_map[action_id] = {
                    "state_id": state_id,
                    "env_action": {"action": "OpenObject", "object": state_id},
                    "action_type": "open_container",
                    "p_detect": max(ctx.camera_coverage, 0.85),
                    "revisit_count": revisit_count,
                    "nav_distance_m": nav_distance_m,
                }
            else:
                action_id = self.action_for_anchor(state_id)
                action_map[action_id] = {
                    "state_id": state_id,
                    "env_action": {"action": "InspectObject", "object": state_id},
                    "action_type": "inspect_anchor",
                    "p_detect": max(ctx.camera_coverage, 0.65),
                    "revisit_count": revisit_count,
                    "nav_distance_m": nav_distance_m,
                }

        if not action_map:
            return None

        max_nav_distance = max(
            (float(spec.get("nav_distance_m", 0.0)) for spec in action_map.values()),
            default=0.0,
        )
        for spec in action_map.values():
            dist_m = float(spec.get("nav_distance_m", 0.0))
            spec["nav_distance_norm"] = (dist_m / max_nav_distance) if max_nav_distance > 0.0 else 0.0

        # abort_local: the planner can always choose to give up.  No env action
        # is executed; the backend detects this and terminates.
        action_map[self.ABORT_ACTION] = {
            "state_id": self.OUT_OF_SUPPORT,
            "env_action": None,
            "action_type": "abort_local",
            "p_detect": 0.0,
            "revisit_count": 0,
            "nav_distance_m": 0.0,
            "nav_distance_norm": 0.0,
        }

        return CompiledPOMDP(
            level="anchor",
            target_object_id=ctx.object_id,
            target_category=ctx.object_category,
            state_ids=candidate_states + [self.OUT_OF_SUPPORT],
            action_ids=list(action_map.keys()),
            observation_bins=["none", "very_low", "low", "medium", "high"],
            initial_belief=initial_belief,
            metadata={
                "action_map": action_map,
                "camera_coverage": ctx.camera_coverage,
                "failed_anchor_ids": list(ctx.failed_anchor_ids),
                "distance_cost_scale": ctx.distance_cost_scale,
            },
        )

    def action_for_anchor(self, anchor_id: str) -> str:
        return f"{self.INSPECT_PREFIX}{anchor_id}"

    def action_for_open(self, anchor_id: str) -> str:
        return f"{self.OPEN_PREFIX}{anchor_id}"

    def to_env_action(
        self, compiled: CompiledPOMDP, action: str
    ) -> Optional[Dict[str, str]]:
        """Return the environment action dict for *action*, or None for abort_local."""
        action_spec = compiled.metadata.get("action_map", {}).get(action)
        if isinstance(action_spec, dict):
            return action_spec.get("env_action")  # may be None for abort_local
        return None

    def _normalise(self, probs: Dict[str, float]) -> Dict[str, float]:
        positive = {key: max(0.0, float(value)) for key, value in probs.items()}
        total = sum(positive.values())
        if total <= 0.0:
            return {}
        return {key: value / total for key, value in positive.items()}
