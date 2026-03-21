import pytest
from unittest.mock import MagicMock
from kg_adapt.agent import KGAdaptAgent
from kg_adapt.kg.graph import KGEdge, KGNode, KnowledgeGraph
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


def test_agent_falls_back_to_search_after_direct_failure():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object", attributes={"category": "Cup"}))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.95, source="observed"))

    agent = KGAdaptAgent(schema=_make_schema(), kg=kg)
    agent._run_direct_step = MagicMock(return_value=False)
    agent._run_search_step = MagicMock(return_value=True)

    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup_01,table_01)"],
        tag=PredicateTag(name="on", certainty=0.0),
    )

    result = agent.run(TaskGraph(steps=[step]), env=MagicMock())
    edge = kg.get_edges("cup_01", "table_01")[0]

    assert result["completed"] is True
    assert agent._run_search_step.called
    assert edge.times_failed == 1
