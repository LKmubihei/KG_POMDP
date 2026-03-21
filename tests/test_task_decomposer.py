"""Unit tests for LLMTaskDecomposer, DecomposedStep, and related agent methods."""
from __future__ import annotations
import json
import pytest
from unittest.mock import MagicMock
from dataclasses import dataclass
from typing import Any, Dict

from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.tagger.task_decomposer import DecomposedStep, LLMTaskDecomposer
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.agent import KGAdaptAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_schema() -> HumanSchema:
    return HumanSchema(
        deterministic_candidates=["on", "in"],
        always_uncertain=[],
        ontology={},
    )


def _make_mock_client(response_str: str) -> Any:
    """Return a mock OpenAI-style client that always yields *response_str*."""
    client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = response_str
    client.chat.completions.create.return_value = mock_resp
    return client


def _make_kg_with_categories() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="plate_01", type="object",
                       attributes={"category": "Plate"}, certainty=0.9))
    kg.add_node(KGNode(id="plate_02", type="object",
                       attributes={"category": "plate"}, certainty=0.5))
    kg.add_node(KGNode(id="table_01", type="object",
                       attributes={"category": "DiningTable"}, certainty=1.0))
    kg.add_node(KGNode(id="room_k", type="location",
                       attributes={"subtype": "room", "room_type": "Kitchen"},
                       certainty=1.0))
    return kg


# ---------------------------------------------------------------------------
# DecomposedStep
# ---------------------------------------------------------------------------

class TestDecomposedStep:
    def test_valid_construction(self):
        s = DecomposedStep(
            relation="on",
            child_category="Apple",
            parent_category="Plate",
            predicate_name="apple_on_plate",
            certainty_hint=0.3,
        )
        assert s.child_category == "Apple"
        assert s.certainty_hint == pytest.approx(0.3)

    def test_default_certainty_hint_zero(self):
        s = DecomposedStep("on", "Apple", "Plate", "apple_on_plate")
        assert s.certainty_hint == pytest.approx(0.0)

    def test_invalid_certainty_hint_raises(self):
        with pytest.raises(ValueError):
            DecomposedStep("on", "A", "B", "a_b", certainty_hint=1.5)

    def test_certainty_hint_boundary_values(self):
        s0 = DecomposedStep("on", "A", "B", "ab", certainty_hint=0.0)
        s1 = DecomposedStep("on", "A", "B", "ab", certainty_hint=1.0)
        assert s0.certainty_hint == 0.0
        assert s1.certainty_hint == 1.0


# ---------------------------------------------------------------------------
# LLMTaskDecomposer._parse_response
# ---------------------------------------------------------------------------

class TestParseResponse:
    def _decomposer(self) -> LLMTaskDecomposer:
        return LLMTaskDecomposer(client=MagicMock(), model="test")

    def test_happy_path(self):
        raw = json.dumps([
            {"relation": "on", "child_category": "Apple",
             "parent_category": "Plate", "predicate_name": "apple_on_plate",
             "certainty_hint": 0.2},
        ])
        steps = self._decomposer()._parse_response(raw)
        assert len(steps) == 1
        assert steps[0].relation == "on"
        assert steps[0].child_category == "Apple"
        assert steps[0].certainty_hint == pytest.approx(0.2)

    def test_missing_certainty_hint_defaults_to_zero(self):
        raw = json.dumps([
            {"relation": "in", "child_category": "Fork",
             "parent_category": "Drawer", "predicate_name": "fork_in_drawer"},
        ])
        steps = self._decomposer()._parse_response(raw)
        assert steps[0].certainty_hint == pytest.approx(0.0)

    def test_multiple_steps_ordered(self):
        items = [
            {"relation": "on", "child_category": "A", "parent_category": "B",
             "predicate_name": "a_on_b", "certainty_hint": 0.0},
            {"relation": "in", "child_category": "C", "parent_category": "D",
             "predicate_name": "c_in_d", "certainty_hint": 1.0},
        ]
        steps = self._decomposer()._parse_response(json.dumps(items))
        assert len(steps) == 2
        assert steps[0].predicate_name == "a_on_b"
        assert steps[1].predicate_name == "c_in_d"

    def test_malformed_json_returns_empty(self):
        steps = self._decomposer()._parse_response("not valid json {{")
        assert steps == []

    def test_missing_required_field_returns_empty(self):
        raw = json.dumps([{"relation": "on"}])  # missing child_category etc.
        steps = self._decomposer()._parse_response(raw)
        assert steps == []

    def test_empty_array_returns_empty(self):
        steps = self._decomposer()._parse_response("[]")
        assert steps == []


# ---------------------------------------------------------------------------
# LLMTaskDecomposer.decompose
# ---------------------------------------------------------------------------

class TestDecompose:
    def test_happy_path_calls_llm(self):
        payload = [
            {"relation": "on", "child_category": "Apple",
             "parent_category": "Plate", "predicate_name": "apple_on_plate",
             "certainty_hint": 0.0},
        ]
        client = _make_mock_client(json.dumps(payload))
        decomposer = LLMTaskDecomposer(client=client, model="gpt-4o")
        steps = decomposer.decompose("prepare breakfast", ["Apple", "Plate"])
        assert len(steps) == 1
        assert steps[0].predicate_name == "apple_on_plate"
        client.chat.completions.create.assert_called_once()

    def test_api_failure_returns_empty(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("network error")
        decomposer = LLMTaskDecomposer(client=client, model="gpt-4o")
        steps = decomposer.decompose("prepare breakfast", [])
        assert steps == []

    def test_prompt_contains_goal(self):
        client = _make_mock_client("[]")
        decomposer = LLMTaskDecomposer(client=client, model="gpt-4o")
        decomposer.decompose("serve dinner", ["Plate"])
        call_kwargs = client.chat.completions.create.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs.args[0] \
            if call_kwargs.args else call_kwargs.kwargs["messages"]
        # Find the user message content
        content = next(m["content"] for m in messages if m["role"] == "user")
        assert "serve dinner" in content
        assert "Plate" in content


# ---------------------------------------------------------------------------
# KnowledgeGraph.get_nodes_by_category
# ---------------------------------------------------------------------------

class TestGetNodesByCategory:
    def test_exact_match(self):
        kg = _make_kg_with_categories()
        nodes = kg.get_nodes_by_category("DiningTable")
        assert len(nodes) == 1
        assert nodes[0].id == "table_01"

    def test_case_insensitive(self):
        kg = _make_kg_with_categories()
        nodes = kg.get_nodes_by_category("plate")
        assert {n.id for n in nodes} == {"plate_01", "plate_02"}

    def test_no_match_returns_empty(self):
        kg = _make_kg_with_categories()
        assert kg.get_nodes_by_category("NonExistent") == []

    def test_nodes_without_category_excluded(self):
        kg = KnowledgeGraph()
        kg.add_node(KGNode(id="x", type="object", attributes={}, certainty=1.0))
        assert kg.get_nodes_by_category("anything") == []


# ---------------------------------------------------------------------------
# KGAdaptAgent._ground_step
# ---------------------------------------------------------------------------

class TestGroundStep:
    def _agent(self, kg: KnowledgeGraph) -> KGAdaptAgent:
        return KGAdaptAgent(schema=_make_schema(), kg=kg)

    def test_both_known_resolves_to_ids(self):
        kg = _make_kg_with_categories()
        agent = self._agent(kg)
        spec = DecomposedStep("on", "Plate", "DiningTable", "plate_on_table", 1.0)
        goal_cond, child_id, parent_id = agent._ground_step(spec)
        assert child_id == "plate_01"  # highest certainty Plate
        assert parent_id == "table_01"
        assert goal_cond == "on(plate_01,table_01)"

    def test_unknown_child_becomes_placeholder(self):
        kg = _make_kg_with_categories()
        agent = self._agent(kg)
        spec = DecomposedStep("on", "Apple", "Plate", "apple_on_plate", 0.0)
        goal_cond, child_id, parent_id = agent._ground_step(spec)
        assert child_id == "?Apple"
        assert parent_id == "plate_01"
        assert "?Apple" in goal_cond

    def test_unknown_parent_becomes_placeholder(self):
        kg = KnowledgeGraph()  # empty
        agent = self._agent(kg)
        spec = DecomposedStep("on", "Apple", "Plate", "apple_on_plate", 0.0)
        _, child_id, parent_id = agent._ground_step(spec)
        assert child_id == "?Apple"
        assert parent_id == "?Plate"

    def test_highest_certainty_node_chosen(self):
        kg = _make_kg_with_categories()  # plate_01=0.9, plate_02=0.5
        agent = self._agent(kg)
        spec = DecomposedStep("on", "Plate", "DiningTable", "plate_on_table", 1.0)
        _, child_id, _ = agent._ground_step(spec)
        assert child_id == "plate_01"  # 0.9 > 0.5


# ---------------------------------------------------------------------------
# KGAdaptAgent.decompose_and_run — no LLM raises RuntimeError
# ---------------------------------------------------------------------------

class TestDecomposeAndRun:
    def test_raises_without_llm_client(self):
        agent = KGAdaptAgent(schema=_make_schema())
        with pytest.raises(RuntimeError, match="No LLM client"):
            agent.decompose_and_run("prepare breakfast", env=MagicMock())

    def test_empty_decomposition_returns_not_completed(self):
        client = _make_mock_client("[]")  # LLM returns no steps
        agent = KGAdaptAgent(schema=_make_schema(), llm_client=client)
        result = agent.decompose_and_run("prepare breakfast", env=MagicMock())
        assert result["completed"] is False
        assert result["outer_steps"] == 0

    def test_full_pipeline_with_known_objects(self):
        """All objects already in KG → no room search needed."""
        # KG has all objects
        kg = KnowledgeGraph()
        kg.add_node(KGNode(id="plate_01", type="object",
                           attributes={"category": "Plate"}, certainty=1.0))
        kg.add_node(KGNode(id="table_01", type="object",
                           attributes={"category": "DiningTable"}, certainty=1.0))
        kg.add_edge(KGEdge(src="plate_01", dst="table_01", relation="on", weight=1.0))

        payload = json.dumps([
            {"relation": "on", "child_category": "Plate",
             "parent_category": "DiningTable",
             "predicate_name": "plate_on_table", "certainty_hint": 1.0},
        ])
        annotation = json.dumps([
            {"predicate": "plate_on_table", "certainty": 0.95, "rationale": "test"},
        ])

        call_count = {"n": 0}
        client = MagicMock()

        def fake_create(**kwargs):
            call_count["n"] += 1
            resp = MagicMock()
            content = payload if call_count["n"] == 1 else annotation
            resp.choices[0].message.content = content
            return resp

        client.chat.completions.create = fake_create

        env = MagicMock()

        @dataclass
        class _Obs:
            success: bool
            state: Dict[str, Any]

        env.execute.return_value = _Obs(success=True, state={})

        agent = KGAdaptAgent(schema=_make_schema(), kg=kg, llm_client=client)
        result = agent.decompose_and_run("prepare breakfast", env)
        assert result["completed"] is True


# ---------------------------------------------------------------------------
# KGAdaptAgent._search_rooms_for_category
# ---------------------------------------------------------------------------

@dataclass
class _SimpleObs:
    success: bool
    state: Dict[str, Any]


class TestSearchRoomsForCategory:
    def _make_kg_with_room(self) -> KnowledgeGraph:
        kg = KnowledgeGraph()
        kg.add_node(KGNode(id="room_k", type="location",
                           attributes={"subtype": "room", "room_type": "Kitchen"},
                           certainty=1.0))
        return kg

    def test_returns_none_when_no_rooms(self):
        kg = KnowledgeGraph()  # no rooms
        agent = KGAdaptAgent(schema=_make_schema(), kg=kg)
        env = MagicMock()
        result = agent._search_rooms_for_category("Apple", env)
        assert result is None

    def test_finds_category_after_room_visit(self):
        kg = self._make_kg_with_room()
        agent = KGAdaptAgent(schema=_make_schema(), kg=kg)

        def fake_execute(action):
            if action.get("action", "").startswith("WalkToRoom_"):
                # Reveal Apple in KG after visiting the room
                kg.add_node(KGNode(id="apple_99", type="object",
                                   attributes={"category": "Apple"}, certainty=0.8))
            return _SimpleObs(success=True, state={})

        env = MagicMock()
        env.execute.side_effect = fake_execute

        found = agent._search_rooms_for_category("Apple", env)
        assert found == "apple_99"

    def test_returns_none_when_not_found_in_any_room(self):
        kg = self._make_kg_with_room()
        agent = KGAdaptAgent(schema=_make_schema(), kg=kg)

        env = MagicMock()
        env.execute.return_value = _SimpleObs(success=True, state={})

        found = agent._search_rooms_for_category("Unicorn", env)
        assert found is None
