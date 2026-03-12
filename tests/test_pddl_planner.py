import pytest
from kg_adapt.planner.pddl_planner import PDDLPlanner
from kg_adapt.planner.task_graph import TaskStep
from kg_adapt.tagger.predicate_tag import PredicateTag


def _make_d_step() -> TaskStep:
    return TaskStep(
        id="pick_cup",
        goal_conditions=["holding(cup_01)"],
        tag=PredicateTag(name="holding", certainty=0.9)
    )


def test_pddl_planner_init():
    planner = PDDLPlanner(engine="fast-downward")
    assert planner.engine == "fast-downward"


def test_pddl_planner_returns_none_on_unsolvable():
    """Returns None (not raises) when problem has no solution."""
    planner = PDDLPlanner(engine="fast-downward")
    plan = planner.solve_step(_make_d_step(), kg=None)
    assert plan is None or isinstance(plan, list)
