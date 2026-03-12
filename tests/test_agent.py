import pytest
from unittest.mock import MagicMock
from kg_adapt.agent import KGAdaptAgent
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.tagger.predicate_tag import PredicateTag


def _make_schema() -> HumanSchema:
    return HumanSchema(
        deterministic_candidates=["on"],
        always_uncertain=["holding"],
        ontology={}
    )


def test_agent_init():
    agent = KGAdaptAgent(schema=_make_schema(), max_outer_steps=5, max_inner_steps=3)
    assert agent.max_outer_steps == 5


def test_agent_runs_without_env():
    """Agent should complete when task_graph is empty."""
    agent = KGAdaptAgent(schema=_make_schema())
    task_graph = TaskGraph(steps=[])
    result = agent.run(task_graph=task_graph, env=MagicMock())
    assert result["completed"] is True
    assert result["outer_steps"] == 0
