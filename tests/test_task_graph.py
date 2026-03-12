import pytest
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.tagger.predicate_tag import PredicateTag


def _make_step(name: str, label: str = "D") -> TaskStep:
    return TaskStep(
        id=name,
        goal_conditions=[f"done({name})"],
        tag=PredicateTag(name=name, certainty=0.9 if label == "D" else 0.5)
    )


def test_task_graph_next_step_returns_first_incomplete():
    tg = TaskGraph(steps=[_make_step("a"), _make_step("b")])
    step = tg.next_step()
    assert step is not None
    assert step.id == "a"


def test_task_graph_mark_done_advances():
    tg = TaskGraph(steps=[_make_step("a"), _make_step("b")])
    step_a = tg.next_step()
    tg.mark_done(step_a)
    step_b = tg.next_step()
    assert step_b.id == "b"


def test_task_graph_is_complete():
    tg = TaskGraph(steps=[_make_step("a")])
    assert tg.is_complete() is False
    tg.mark_done(tg.next_step())
    assert tg.is_complete() is True


def test_task_graph_next_step_returns_none_when_complete():
    tg = TaskGraph(steps=[_make_step("a")])
    tg.mark_done(tg.next_step())
    assert tg.next_step() is None


def test_task_graph_mark_failed():
    tg = TaskGraph(steps=[_make_step("a")])
    tg.mark_failed(tg.next_step())
    assert tg.has_failed_steps() is True
