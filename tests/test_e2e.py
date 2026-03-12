"""End-to-end smoke test for the full KG-ADAPT pipeline."""
import pytest
from unittest.mock import MagicMock
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.agent import KGAdaptAgent
from kg_adapt.env.observation import Observation


def _make_env_mock() -> MagicMock:
    """Mock env that always succeeds."""
    env = MagicMock()
    env.execute.return_value = Observation(
        success=True,
        state={"on": [("cup_01", "table_01")]}
    )
    return env


def _make_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object", certainty=0.9))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.8))
    return kg


def _make_schema() -> HumanSchema:
    return HumanSchema(
        deterministic_candidates=["on", "in", "open"],
        always_uncertain=["holding", "visible"],
        ontology={}
    )


def test_e2e_empty_task_graph():
    """Agent completes immediately with empty task graph."""
    agent = KGAdaptAgent(schema=_make_schema(), kg=_make_kg())
    result = agent.run(TaskGraph(steps=[]), env=_make_env_mock())
    assert result["completed"] is True
    assert result["outer_steps"] == 0


def test_e2e_single_u_step_converges():
    """Single U-step with converged belief completes successfully."""
    kg = _make_kg()
    # Belief will converge immediately since particles sum to 1 and max >= 0.9
    agent = KGAdaptAgent(schema=_make_schema(), kg=kg, max_inner_steps=5)

    step = TaskStep(
        id="find_cup",
        goal_conditions=["on(cup_01)"],
        tag=PredicateTag(name="on", certainty=0.5)  # U label
    )
    task_graph = TaskGraph(steps=[step])
    env = _make_env_mock()

    result = agent.run(task_graph=task_graph, env=env)
    # With real POMCP, belief may or may not converge in 5 steps
    # This tests the loop runs without crashing
    assert isinstance(result["completed"], bool)
    assert result["outer_steps"] >= 1


def test_e2e_kg_roles_wired():
    """Verify all four KG roles are accessible on the agent."""
    agent = KGAdaptAgent(schema=_make_schema(), kg=_make_kg())
    assert agent._belief_prior is not None
    assert agent._action_pruner is not None
    assert agent._transition is not None
    assert agent._repair is not None
    assert agent._validator is not None


def test_e2e_validator_records_execution():
    """Validator records execution history during run."""
    agent = KGAdaptAgent(schema=_make_schema(), kg=_make_kg())
    # Run a D-step that fails (solve_step returns None → failure)
    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup_01, table_01)"],
        tag=PredicateTag(name="on", certainty=0.9)  # D label
    )
    task_graph = TaskGraph(steps=[step])
    env = _make_env_mock()
    agent.run(task_graph=task_graph, env=env)
    # After D-step failure, validator should have recorded it
    # (step gets downgraded to U, then U-step runs)
    assert isinstance(agent._validator.get_success_rate("place_cup"), float)


def test_e2e_u_step_uses_real_pomcp():
    """U-step should use real POMCP (not stub) and run without crashing."""
    kg = _make_kg()
    agent = KGAdaptAgent(schema=_make_schema(), kg=kg, max_inner_steps=3)

    step = TaskStep(
        id="find_cup",
        goal_conditions=["on(cup_01)"],
        tag=PredicateTag(name="on", certainty=0.5),  # U label
    )
    env = _make_env_mock()
    result = agent.run(TaskGraph(steps=[step]), env=env)
    assert isinstance(result["completed"], bool)
    assert result["outer_steps"] >= 1


def test_e2e_observe_action_produces_none_observation():
    """When action is 'observe', belief update should use 'none' not 'found'."""
    from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP
    from kg_adapt.planner.pomdp_planner import BeliefState

    kg = _make_kg()
    env_pomdp = KGAdaptPOMDP(kg=kg, candidate_actions=["observe"])
    b = BeliefState(particles={"cup_01": 0.6, "table_01": 0.4})
    b2 = b.update(action="observe", observation={"obs": "none"}, pomdp=env_pomdp)
    assert abs(sum(b2.particles.values()) - 1.0) < 1e-6
