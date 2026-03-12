import pytest
from kg_adapt.planner.pomdp_planner import POMDPPlanner, BeliefState


def test_belief_state_init():
    belief = BeliefState(particles={"loc_a": 0.7, "loc_b": 0.3})
    assert abs(sum(belief.particles.values()) - 1.0) < 1e-6


def test_belief_state_update():
    belief = BeliefState(particles={"loc_a": 0.7, "loc_b": 0.3})
    obs = {"observed_at": "loc_a"}
    updated = belief.update(action=None, observation=obs)
    assert isinstance(updated, BeliefState)


def test_pomdp_planner_init():
    planner = POMDPPlanner()
    assert planner is not None
