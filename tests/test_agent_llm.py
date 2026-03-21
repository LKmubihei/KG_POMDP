import json
import pytest
from unittest.mock import MagicMock
from kg_adapt.agent import KGAdaptAgent
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.planner.task_graph import TaskGraph, TaskStep


def _make_schema():
    return HumanSchema(
        deterministic_candidates=["on", "in"],
        always_uncertain=["holding"],
        ontology={}
    )


def _make_mock_llm_client(certainty_map: dict):
    """Return a mock OpenAI client that returns given certainties."""
    client = MagicMock()

    def fake_create(**kwargs):
        items = [
            {"predicate": pred, "certainty": cert, "rationale": "mock"}
            for pred, cert in certainty_map.items()
        ]
        response = MagicMock()
        response.choices[0].message.content = json.dumps(items)
        return response

    client.chat.completions.create = fake_create
    return client


def test_agent_has_annotator_when_llm_client_provided():
    client = _make_mock_llm_client({"on": 0.9})
    agent = KGAdaptAgent(schema=_make_schema(), llm_client=client, llm_model="gpt-4o")
    assert agent._annotator is not None


def test_agent_no_annotator_without_llm_client():
    agent = KGAdaptAgent(schema=_make_schema())
    assert agent._annotator is None


def test_annotate_task_updates_step_certainty():
    """annotate_task() should update step tag certainty from LLM response.

    Since annotate_task() now uses grounded goal conditions as keys
    (e.g. "on(cup_01, table_01)"), the mock LLM must return that key.
    """
    client = _make_mock_llm_client({"on(cup_01, table_01)": 0.3})
    agent = KGAdaptAgent(schema=_make_schema(), llm_client=client, llm_model="gpt-4o")

    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup_01, table_01)"],
        tag=PredicateTag(name="on", certainty=0.9),
    )
    task_graph = TaskGraph(steps=[step])
    agent.annotate_task("place cup on table", task_graph)

    assert step.tag.certainty == pytest.approx(0.3)
    assert step.tag.source == "llm"


def test_annotate_task_noop_without_llm_client():
    """annotate_task() should be a no-op when no LLM client is set."""
    agent = KGAdaptAgent(schema=_make_schema())
    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup_01)"],
        tag=PredicateTag(name="on", certainty=0.9),
    )
    task_graph = TaskGraph(steps=[step])
    agent.annotate_task("place cup", task_graph)
    assert step.tag.certainty == pytest.approx(0.9)


def test_annotate_task_skips_always_uncertain():
    """annotate_task() should not override always_uncertain predicates."""
    client = _make_mock_llm_client({"holding": 0.95})
    agent = KGAdaptAgent(schema=_make_schema(), llm_client=client, llm_model="gpt-4o")
    step = TaskStep(
        id="hold_cup",
        goal_conditions=["holding(cup_01)"],
        tag=PredicateTag(name="holding", certainty=0.1),
    )
    task_graph = TaskGraph(steps=[step])
    agent.annotate_task("hold cup", task_graph)
    assert step.tag.certainty < 0.8
