from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
import networkx as nx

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

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"weight must be in [0,1], got {self.weight}")


TupleKey = tuple  # (src, dst, relation)


class KnowledgeGraph:
    """Unified knowledge graph for world model representation."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._nodes: Dict[str, KGNode] = {}
        self._edges: Dict[tuple, KGEdge] = {}

    def add_node(self, node: KGNode) -> None:
        """Add or replace a node in the graph."""
        self._nodes[node.id] = node
        self.graph.add_node(node.id, type=node.type, certainty=node.certainty,
                            attributes=node.attributes)

    def add_edge(self, edge: KGEdge) -> None:
        """Add or replace an edge in the graph."""
        key = (edge.src, edge.dst, edge.relation)
        self._edges[key] = edge
        self.graph.add_edge(edge.src, edge.dst, relation=edge.relation,
                            weight=edge.weight, source=edge.source)

    def get_node(self, node_id: str) -> Optional[KGNode]:
        """Retrieve a node by ID, or None if not found."""
        return self._nodes.get(node_id)

    def get_edges(self, src: str, dst: Optional[str] = None) -> list:
        """Get edges from src, optionally filtered by dst."""
        return [
            edge for (s, d, _), edge in self._edges.items()
            if s == src and (dst is None or d == dst)
        ]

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

        # Collect observed (src, dst, predicate) keys
        observed_keys: set = set()
        for predicate, instances in observation.state.items():
            for instance in instances:
                if len(instance) == 2:
                    src, dst = str(instance[0]), str(instance[1])
                    observed_keys.add((src, dst, predicate))
                    key = (src, dst, predicate)
                    if key in self._edges:
                        self._edges[key].weight = 1.0
                        self._edges[key].source = "observed"
                        self.graph[src][dst]["weight"] = 1.0
                        self.graph[src][dst]["source"] = "observed"
                    else:
                        self.add_edge(KGEdge(src=src, dst=dst, relation=predicate,
                                             weight=1.0, source="observed"))

        # Soft-downweight inferred edges not in this observation
        for key, edge in list(self._edges.items()):
            if edge.source != "observed" and key not in observed_keys:
                edge.weight = max(0.0, edge.weight * 0.5)
                if self.graph.has_edge(edge.src, edge.dst):
                    self.graph[edge.src][edge.dst]["weight"] = edge.weight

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
