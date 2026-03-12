import pytest
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.kg.action_pruner import KGActionPruner


def _make_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.8))
    return kg


def test_pruner_keeps_feasible_actions():
    kg = _make_kg()
    pruner = KGActionPruner(kg)
    actions = [{"action": "PickUp", "object": "cup_01"}]
    result = pruner.prune(actions, current_state={})
    assert len(result) == 1


def test_pruner_removes_zero_weight_objects():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="ghost_obj", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="ghost_obj", dst="table_01", relation="on", weight=0.0))
    pruner = KGActionPruner(kg)
    actions = [{"action": "PickUp", "object": "ghost_obj"}]
    # All pruned → fallback returns full set
    result = pruner.prune(actions, current_state={})
    assert result == actions  # fallback


def test_pruner_keeps_unknown_objects():
    kg = KnowledgeGraph()
    pruner = KGActionPruner(kg)
    actions = [{"action": "PickUp", "object": "unknown_obj"}]
    result = pruner.prune(actions, current_state={})
    assert len(result) == 1


def test_pruner_get_reachable_objects():
    kg = _make_kg()
    pruner = KGActionPruner(kg)
    reachable = pruner.get_reachable_objects(relation="on")
    assert "cup_01" in reachable
    assert "table_01" in reachable
