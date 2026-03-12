import pytest
from unittest.mock import MagicMock
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.planner.pomdp_planner import BeliefState, POMDPPlanner
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP


def _make_kg():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object", certainty=0.9))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.8))
    return kg


def test_belief_state_from_dict():
    b = BeliefState(particles={"cup_01": 0.8, "table_01": 0.2})
    assert abs(sum(b.particles.values()) - 1.0) < 1e-6


def test_belief_state_is_converged_true():
    b = BeliefState(particles={"cup_01": 0.95, "table_01": 0.05})
    assert b.is_converged(threshold=0.9) is True


def test_belief_state_is_converged_false():
    b = BeliefState(particles={"cup_01": 0.5, "table_01": 0.5})
    assert b.is_converged(threshold=0.9) is False


def test_belief_state_update_returns_new_belief():
    kg = _make_kg()
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["observe", "PickUp"])
    b = BeliefState(particles={"cup_01": 0.6, "table_01": 0.4})
    b2 = b.update(action="observe", observation={"obs": "none"}, pomdp=env)
    assert isinstance(b2, BeliefState)
    assert len(b2.particles) > 0


def test_pomdp_planner_solve_returns_callable():
    kg = _make_kg()
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["observe", "PickUp"])
    planner = POMDPPlanner()
    b = BeliefState(particles={"cup_01": 0.7, "table_01": 0.3})
    policy = planner.solve(b, pomdp=env, n_simulations=5)
    assert callable(policy)


def test_pomdp_planner_policy_returns_action():
    kg = _make_kg()
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["observe", "PickUp"])
    planner = POMDPPlanner()
    b = BeliefState(particles={"cup_01": 0.7, "table_01": 0.3})
    policy = planner.solve(b, pomdp=env, n_simulations=5)
    action = policy(b)
    assert action in ["observe", "PickUp"]


def test_belief_state_update_no_pomdp_copies():
    b = BeliefState(particles={"cup_01": 1.0})
    b2 = b.update(action="observe", observation="none", pomdp=None)
    assert b2.particles == b.particles


def test_to_pp_belief_roundtrip():
    b = BeliefState(particles={"cup_01": 0.7, "table_01": 0.3})
    pp = b.to_pp_belief()
    b2 = BeliefState.from_pp_belief(pp)
    assert set(b2.particles.keys()) == {"cup_01", "table_01"}
    assert abs(sum(b2.particles.values()) - 1.0) < 1e-6


def test_from_pp_belief_empty():
    from POMDPPlanners.core.belief import WeightedParticleBeliefStateUpdate
    import sys
    from pathlib import Path
    pp_root = Path("/home/pc/KG_pomdp/POMDPPlanners")
    if str(pp_root) not in sys.path:
        sys.path.insert(0, str(pp_root))
    pp = WeightedParticleBeliefStateUpdate(particles=[], weights=[])
    b = BeliefState.from_pp_belief(pp)
    assert b.particles == {}


def test_most_likely_empty():
    b = BeliefState(particles={})
    assert b.most_likely() == ""


def test_belief_update_resamples_all_particles():
    """After update, particle count stays same and weights sum to 1."""
    kg = _make_kg()
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["PickUp"])
    b = BeliefState(particles={"cup_01": 0.5, "table_01": 0.5})
    b2 = b.update(action="PickUp", observation={"obs": "found"}, pomdp=env)
    assert isinstance(b2, BeliefState)
    # Weights must sum to 1
    assert abs(sum(b2.particles.values()) - 1.0) < 1e-6
    # Particle count stays the same (not growing)
    assert len(b2.particles) <= 2
