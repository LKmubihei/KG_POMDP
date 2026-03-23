from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple
import networkx as nx

# Edge relations that represent scene structure (room layout, receptacle placement).
# These never decay — a CounterTop stays in the Kitchen regardless of task count.
_STRUCTURAL_RELATIONS = {"in_room", "part_of", "attached_to"}
_STRUCTURAL_SUBTYPES = {"room", "receptacle"}
_SOURCE_RELIABILITY = {
    "observed": 1.0,
    "inferred_kg": 0.8,
    "inferred_llm": 0.6,
}
_DEFAULT_CATEGORY_VOLATILITY = {
    "AlarmClock": 0.8,
    "Laptop": 1.2,
    "Mug": 1.2,
    "Plate": 1.05,
    "RemoteControl": 1.4,
    "Book": 1.1,
    "default": 1.0,
}
_POSTERIOR_PRIOR_ALPHA = 1.0
_POSTERIOR_PRIOR_BETA = 1.0
_INITIAL_EVIDENCE_STRENGTH = 8.0
_POSITIVE_EVIDENCE_SCALE = 8.0
_POSITIVE_RECOVERY_SCALE = 4.0
_CONTRADICTION_EVIDENCE_SCALE = 5.0
_COMPETITOR_EVIDENCE_SCALE = 2.0

__all__ = ["KGNode", "KGEdge", "KnowledgeGraph"]


@dataclass
class KGNode:
    """Knowledge graph node representing objects, locations, or states."""

    id: str
    type: Literal["object", "location", "state"]
    attributes: Dict[str, Any] = field(default_factory=dict)
    certainty: float = 1.0  # [0, 1]

    def __post_init__(self) -> None:
        if not 0.0 <= self.certainty <= 1.0:
            raise ValueError(f"certainty must be in [0,1], got {self.certainty}")


@dataclass
class KGEdge:
    """Knowledge graph edge representing relations between nodes."""

    src: str
    dst: str
    relation: str  # "on", "in", "near", "blocks"
    weight: float = 1.0  # relation strength/confidence [0, 1]
    source: Literal["observed", "inferred_llm", "inferred_kg"] = "observed"
    memory_confidence: Optional[float] = None
    evidence_alpha: float = 0.0
    evidence_beta: float = 0.0
    last_observed_task: int = 0  # task index when this edge was last observed
    last_decay_task: int = 0
    last_observation_confidence: float = 1.0
    times_verified: int = 0
    times_failed: int = 0
    last_failed_task: Optional[int] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"weight must be in [0,1], got {self.weight}")
        if self.memory_confidence is None:
            self.memory_confidence = self.weight
        if not 0.0 <= self.memory_confidence <= 1.0:
            raise ValueError(f"memory_confidence must be in [0,1], got {self.memory_confidence}")
        if not 0.0 <= self.last_observation_confidence <= 1.0:
            raise ValueError(
                "last_observation_confidence must be in [0,1], "
                f"got {self.last_observation_confidence}"
            )
        if self.evidence_alpha <= 0.0 or self.evidence_beta <= 0.0:
            self.evidence_alpha, self.evidence_beta = _posterior_from_confidence(self.memory_confidence)
        self.weight = self.memory_confidence


TupleKey = tuple  # (src, dst, relation)


class KnowledgeGraph:
    """Unified knowledge graph for world model representation."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._nodes: Dict[str, KGNode] = {}
        self._edges: Dict[tuple, KGEdge] = {}
        self._current_task: int = 0  # incremented by decay_on_new_task()
        self._default_decay: float = 0.9
        self._category_volatility: Dict[str, float] = dict(_DEFAULT_CATEGORY_VOLATILITY)

    def add_node(self, node: KGNode) -> None:
        """Add or replace a node in the graph."""
        self._nodes[node.id] = node
        self.graph.add_node(node.id, type=node.type, certainty=node.certainty,
                            attributes=node.attributes)

    def add_edge(self, edge: KGEdge) -> None:
        """Add or replace an edge in the graph."""
        key = (edge.src, edge.dst, edge.relation)
        self._edges[key] = edge
        self._sync_edge(edge)

    def get_node(self, node_id: str) -> Optional[KGNode]:
        """Retrieve a node by ID, or None if not found."""
        return self._nodes.get(node_id)

    def get_edges(self, src: str, dst: Optional[str] = None) -> list:
        """Get edges from src, optionally filtered by dst."""
        return [
            edge for (s, d, _), edge in self._edges.items()
            if s == src and (dst is None or d == dst)
        ]

    def candidate_locations(self, src: Optional[str]) -> List[Tuple[KGEdge, float]]:
        """Return candidate locations for src sorted by persistent-memory score."""
        if not src:
            return []
        scored = []
        for edge in self.get_edges(src):
            score = self.location_score(edge.src, edge.dst, edge.relation)
            scored.append((edge, score))
        scored.sort(key=lambda item: (-item[1], -item[0].weight, item[0].dst))
        return scored

    def best_location(self, src: Optional[str]) -> Tuple[Optional[KGEdge], float]:
        """Return the highest-scoring known location for src, if any."""
        candidates = self.candidate_locations(src)
        if not candidates:
            return None, 0.0
        return candidates[0]

    def location_score(
        self,
        src: str,
        dst: str,
        relation: Optional[str] = None,
    ) -> float:
        """Compute persistent-memory confidence for one object-location edge."""
        edges = self.get_edges(src, dst=dst)
        if relation is not None:
            edges = [edge for edge in edges if edge.relation == relation]
        if not edges:
            return 0.0
        edge = max(edges, key=lambda item: item.memory_confidence)
        same_task_failure_penalty = 0.25 if edge.last_failed_task == self._current_task else 1.0
        return max(0.0, min(1.0, edge.memory_confidence * same_task_failure_penalty))

    def reinforce_location(
        self,
        src: str,
        dst: str,
        relation: str,
        confidence: float = 1.0,
        source: Literal["observed", "inferred_llm", "inferred_kg"] = "observed",
    ) -> KGEdge:
        """Reinforce one object-location edge with a new positive observation."""
        confidence = max(0.0, min(1.0, confidence))
        key = (src, dst, relation)
        source_reliability = _SOURCE_RELIABILITY.get(source, 0.5)
        delta_alpha = 1.0 + _POSITIVE_EVIDENCE_SCALE * source_reliability * confidence
        if key in self._edges:
            edge = self._edges[key]
            edge.source = source
            edge.last_observed_task = self._current_task
            edge.last_decay_task = self._current_task
            edge.last_observation_confidence = confidence
            edge.evidence_alpha += delta_alpha
            edge.times_verified += 1
            if edge.times_failed > 0 and confidence >= 0.7:
                edge.times_failed -= 1
            if edge.evidence_beta > _POSTERIOR_PRIOR_BETA and confidence >= 0.7:
                edge.evidence_beta = max(
                    _POSTERIOR_PRIOR_BETA,
                    edge.evidence_beta - _POSITIVE_RECOVERY_SCALE * source_reliability * confidence,
                )
            self._refresh_memory_confidence(edge)
            self._sync_edge(edge)
            return edge

        edge = KGEdge(
            src=src,
            dst=dst,
            relation=relation,
            weight=confidence,
            source=source,
            memory_confidence=confidence,
            evidence_alpha=_POSTERIOR_PRIOR_ALPHA + delta_alpha,
            evidence_beta=_POSTERIOR_PRIOR_BETA,
            last_observed_task=self._current_task,
            last_decay_task=self._current_task,
            last_observation_confidence=confidence,
            times_verified=1,
        )
        self._refresh_memory_confidence(edge)
        self.add_edge(edge)
        return edge

    def write_through_location(
        self,
        src: str,
        dst: str,
        relation: str,
        confidence: float = 1.0,
        source: Literal["observed", "inferred_llm", "inferred_kg"] = "observed",
    ) -> KGEdge:
        """Commit a manipulation-confirmed object location directly into memory.

        This is stronger than a normal observation update: once the robot has
        just used or placed an object successfully, its current parent should be
        treated as authoritative task-time memory and competing locations should
        be demoted immediately.
        """
        edge = self.reinforce_location(
            src,
            dst,
            relation,
            confidence=confidence,
            source=source,
        )
        self._demote_competing_locations(src, dst, relation)
        return edge

    def penalize_location(
        self,
        src: str,
        dst: str,
        relation: Optional[str] = None,
        factor: float = 0.2,
        reason: str = "direct_failure",
    ) -> None:
        """Demote a stale or contradicted remembered location."""
        factor = max(0.0, min(1.0, factor))
        severity = max(0.0, 1.0 - factor)
        delta_beta = 1.0 + _CONTRADICTION_EVIDENCE_SCALE * severity
        for edge in self.get_edges(src, dst=dst):
            if relation is not None and edge.relation != relation:
                continue
            edge.evidence_beta += delta_beta
            edge.times_failed += 1
            edge.last_failed_task = self._current_task
            edge.last_decay_task = self._current_task
            self._refresh_memory_confidence(edge)
            self._sync_edge(edge)

    def update(self, observation: Any) -> None:
        """Update KG based on new observation.

        Observed relations -> source="observed", weight=1.0
        Unobserved inferred edges -> weight *= 0.5 (soft downweight)
        """
        if not observation.success:
            return

        # Auto-create nodes from metadata["new_nodes"] (populated by _walk_to_room)
        _meta = getattr(observation, "metadata", {}) or {}
        for node_id_str, attrs in _meta.get("new_nodes", {}).items():
            if node_id_str not in self._nodes:
                self.add_node(KGNode(
                    id=node_id_str,
                    type=attrs.get("node_type", "object"),
                    attributes={
                        "category": attrs.get("category", "unknown"),
                        "subtype": attrs.get("subtype", "object"),
                    },
                    certainty=1.0,
                ))

        # Detic detection scores: {epog_id: confidence} — used as edge weight
        # when available; falls back to 1.0 for oracle/non-Detic observations.
        detection_scores: Dict[str, float] = _meta.get("detection_scores", {})

        # Collect observed (src, dst, predicate) keys
        observed_keys: set = set()
        for predicate, instances in observation.state.items():
            for instance in instances:
                if len(instance) == 2:
                    src, dst = str(instance[0]), str(instance[1])
                    observed_keys.add((src, dst, predicate))
                    w = detection_scores.get(src, 1.0)
                    self.reinforce_location(src, dst, predicate, confidence=w, source="observed")
                    self._demote_competing_locations(src, dst, predicate)

        for item in _meta.get("write_through_locations", []):
            src = str(item.get("src", ""))
            dst = str(item.get("dst", ""))
            relation = str(item.get("relation", ""))
            confidence = float(item.get("confidence", 1.0))
            if not src or not dst or not relation:
                continue
            self.write_through_location(
                src,
                dst,
                relation,
                confidence=confidence,
                source="observed",
            )

        # Soft-downweight inferred edges not in this observation
        for key, edge in list(self._edges.items()):
            if edge.source != "observed" and key not in observed_keys:
                new_conf = 0.5 + (edge.memory_confidence - 0.5) * 0.5
                self._set_memory_confidence(edge, new_conf)
                edge.last_decay_task = self._current_task
                self._sync_edge(edge)

    @classmethod
    def build(cls, task: str, human_schema: Any) -> "KnowledgeGraph":
        """Build KG from task description and human schema."""
        kg = cls()
        return kg

    def get_all_nodes(self) -> List[KGNode]:
        """Return all nodes in the graph."""
        return list(self._nodes.values())

    def get_nodes_by_category(self, category: str) -> List[KGNode]:
        """Return all nodes whose attributes['category'] matches (case-insensitive)."""
        cat_lower = category.lower()
        return [
            n for n in self._nodes.values()
            if n.attributes.get("category", "").lower() == cat_lower
        ]

    def query_subgraph(self, task: str) -> nx.DiGraph:
        """Return task-relevant subgraph."""
        return self.graph.copy()

    def start_new_task(
        self,
        lambda_: float = 0.9,
        category_volatility: Optional[Dict[str, float]] = None,
    ) -> None:
        """Apply temporal staleness decay at the start of each new task.

        Only object-placement edges decay (object → receptacle/room).
        Structural edges (receptacle → room, room layout) are exempt —
        scene structure does not change between tasks.

        Call this once per new task before annotate_task() / run().
        """
        self._default_decay = lambda_
        if category_volatility:
            self._category_volatility.update(category_volatility)
        self._current_task += 1
        for key, edge in self._edges.items():
            if edge.last_decay_task >= self._current_task:
                continue
            # Skip structural edges: src is a room/receptacle node
            src_node = self._nodes.get(edge.src)
            if src_node and src_node.attributes.get("subtype") in _STRUCTURAL_SUBTYPES:
                continue
            decay = self._edge_decay(edge, lambda_)
            new_conf = 0.5 + (edge.memory_confidence - 0.5) * decay
            self._set_memory_confidence(edge, new_conf)
            edge.last_decay_task = self._current_task
            self._sync_edge(edge)

    def decay_on_new_task(self, lambda_: float = 0.9) -> None:
        """Backward-compatible alias for start_new_task()."""
        self.start_new_task(lambda_=lambda_)

    def staleness(self, src: str, lambda_: float = 0.9) -> float:
        """Return the staleness factor for object src's best edge.

        Returns the current weight of the best edge, which already reflects
        temporal decay applied by decay_on_new_task(). Range [0, 1].
        Returns 1.0 if no edges exist (unknown object = no staleness penalty).
        """
        edges = self.get_edges(src)
        if not edges:
            return 1.0
        return max(e.memory_confidence for e in edges)

    def save(self, path: str) -> None:
        """Serialize KG to a JSON file.

        Format:
          {
            "current_task": int,
            "nodes": [{id, type, certainty, attributes}, ...],
            "edges": [{src, dst, relation, weight, source, last_observed_task}, ...]
          }
        """
        data = {
            "current_task": self._current_task,
            "nodes": [
                {"id": n.id, "type": n.type,
                 "certainty": n.certainty, "attributes": n.attributes}
                for n in self._nodes.values()
            ],
            "edges": [
                {"src": e.src, "dst": e.dst, "relation": e.relation,
                 "weight": e.weight, "source": e.source,
                 "memory_confidence": e.memory_confidence,
                 "evidence_alpha": e.evidence_alpha,
                 "evidence_beta": e.evidence_beta,
                 "last_observed_task": e.last_observed_task,
                 "last_decay_task": e.last_decay_task,
                 "last_observation_confidence": e.last_observation_confidence,
                 "times_verified": e.times_verified,
                 "times_failed": e.times_failed,
                 "last_failed_task": e.last_failed_task}
                for e in self._edges.values()
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        """Deserialize KG from a JSON file produced by save()."""
        with open(path) as f:
            data = json.load(f)
        kg = cls()
        kg._current_task = data.get("current_task", 0)
        for n in data.get("nodes", []):
            kg.add_node(KGNode(
                id=n["id"], type=n["type"],
                certainty=n.get("certainty", 1.0),
                attributes=n.get("attributes", {}),
            ))
        for e in data.get("edges", []):
            kg.add_edge(KGEdge(
                src=e["src"], dst=e["dst"], relation=e["relation"],
                weight=e.get("weight", 1.0), source=e.get("source", "observed"),
                memory_confidence=e.get("memory_confidence"),
                evidence_alpha=e.get("evidence_alpha", 0.0),
                evidence_beta=e.get("evidence_beta", 0.0),
                last_observed_task=e.get("last_observed_task", 0),
                last_decay_task=e.get("last_decay_task", 0),
                last_observation_confidence=e.get("last_observation_confidence", e.get("weight", 1.0)),
                times_verified=e.get("times_verified", 0),
                times_failed=e.get("times_failed", 0),
                last_failed_task=e.get("last_failed_task"),
            ))
        return kg

    def _sync_edge(self, edge: KGEdge) -> None:
        """Mirror edge fields into the NetworkX graph."""
        self.graph.add_edge(
            edge.src,
            edge.dst,
            relation=edge.relation,
            weight=edge.weight,
            source=edge.source,
            memory_confidence=edge.memory_confidence,
            evidence_alpha=edge.evidence_alpha,
            evidence_beta=edge.evidence_beta,
            last_observed_task=edge.last_observed_task,
            last_decay_task=edge.last_decay_task,
            last_observation_confidence=edge.last_observation_confidence,
            times_verified=edge.times_verified,
            times_failed=edge.times_failed,
            last_failed_task=edge.last_failed_task,
        )

    def _edge_decay(self, edge: KGEdge, lambda_: float) -> float:
        """Return per-task decay factor for one object edge."""
        node = self._nodes.get(edge.src)
        category = node.attributes.get("category", "default") if node else "default"
        volatility = self._category_volatility.get(category, self._category_volatility["default"])
        return max(0.05, min(1.0, lambda_ ** volatility))

    def _demote_competing_locations(self, src: str, dst: str, relation: str) -> None:
        """Demote stale competing locations after observing a new true parent."""
        for edge in self.get_edges(src):
            if edge.dst == dst and edge.relation == relation:
                continue
            edge.evidence_beta += 1.0 + _COMPETITOR_EVIDENCE_SCALE
            edge.last_decay_task = self._current_task
            self._refresh_memory_confidence(edge)
            self._sync_edge(edge)

    def _refresh_memory_confidence(self, edge: KGEdge) -> None:
        """Recompute memory_confidence and keep weight as a compatibility alias."""
        total = edge.evidence_alpha + edge.evidence_beta
        if total <= 0.0:
            edge.memory_confidence = 0.5
        else:
            edge.memory_confidence = max(0.0, min(1.0, edge.evidence_alpha / total))
        edge.weight = edge.memory_confidence

    def _set_memory_confidence(self, edge: KGEdge, confidence: float) -> None:
        """Set memory_confidence directly and re-seed the posterior parameters."""
        edge.memory_confidence = max(0.0, min(1.0, confidence))
        edge.weight = edge.memory_confidence
        edge.evidence_alpha, edge.evidence_beta = _posterior_from_confidence(edge.memory_confidence)


def _posterior_from_confidence(confidence: float) -> Tuple[float, float]:
    """Map a confidence in [0,1] to Beta-style evidence parameters."""
    confidence = max(0.0, min(1.0, confidence))
    alpha = _POSTERIOR_PRIOR_ALPHA + confidence * _INITIAL_EVIDENCE_STRENGTH
    beta = _POSTERIOR_PRIOR_BETA + (1.0 - confidence) * _INITIAL_EVIDENCE_STRENGTH
    return alpha, beta
