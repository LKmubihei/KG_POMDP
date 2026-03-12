import pytest
from unittest.mock import MagicMock
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.kg.repair_engine import KGRepairEngine, RepairResult
from kg_adapt.env.observation import Observation


def _make_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_node(KGNode(id="shelf_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on",
                        weight=0.8, source="observed"))
    kg.add_edge(KGEdge(src="cup_01", dst="shelf_01", relation="on",
                        weight=0.1, source="inferred_llm"))
    return kg


def test_repair_returns_result():
    kg = _make_kg()
    engine = KGRepairEngine(kg)
    obs = Observation(success=False, state={})
    result = engine.repair({"action": "PickUp", "object": "cup_01"}, obs)
    assert isinstance(result, RepairResult)
    assert result.success is True


def test_repair_removes_low_confidence_inferred_edges():
    kg = _make_kg()
    engine = KGRepairEngine(kg)
    kg._edges[("cup_01", "shelf_01", "on")].weight = 0.05
    obs = Observation(success=False, state={})
    result = engine.repair({"action": "PickUp", "object": "cup_01"}, obs)
    assert len(result.repaired_edges) >= 1


def test_repair_computes_reset_belief():
    kg = _make_kg()
    engine = KGRepairEngine(kg)
    obs = Observation(success=True, state={"on": [("cup_01", "table_01")]})
    result = engine.repair({"action": "PickUp", "object": "cup_01"}, obs)
    assert isinstance(result.reset_belief, dict)


def test_repair_with_llm_diagnosis():
    kg = _make_kg()
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="Object was not reachable."))]
    )
    engine = KGRepairEngine(kg, llm_client=mock_client)
    obs = Observation(success=False, state={})
    result = engine.repair({"action": "PickUp", "object": "cup_01"}, obs)
    assert result.diagnosis == "Object was not reachable."
