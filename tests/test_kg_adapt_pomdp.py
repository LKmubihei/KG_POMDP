import pytest
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP

def _make_kg():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object", certainty=0.9))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.8))
    return kg

def test_get_actions():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["PickUp", "LookAt", "observe"])
    assert "PickUp" in env.get_actions()
    assert "observe" in env.get_actions()

def test_state_transition_listen_stays():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    model = env.state_transition_model(state="cup_01", action="observe")
    samples = model.sample(n_samples=10)
    assert all(isinstance(s, str) for s in samples)
    assert all(s == "cup_01" for s in samples)

def test_observation_model_returns_distribution():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    obs_model = env.observation_model(next_state="cup_01", action="observe")
    obs = obs_model.sample()[0]
    assert obs in ["found", "not_found", "none"]

def test_reward_pickup_success():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["PickUp"])
    r = env.reward(state="cup_01", action="PickUp")
    assert isinstance(r, float)

def test_is_terminal_false_by_default():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    assert env.is_terminal("cup_01") is False

def test_initial_state_dist_samples_kg_nodes():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    dist = env.initial_state_dist()
    s = dist.sample()[0]
    assert s in ["cup_01", "table_01"]

def test_is_equal_observation():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    assert env.is_equal_observation("found", "found") is True
    assert env.is_equal_observation("found", "not_found") is False

def test_is_terminal_always_false():
    # KGAdaptPOMDP is a localization POMDP: exit is controlled by
    # BeliefState.is_converged(), not by a terminal state.  is_terminal()
    # should always return False regardless of goal_state.
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["PickUp"], goal_state="cup_01")
    assert env.is_terminal("cup_01") is False
    assert env.is_terminal("table_01") is False

def test_initial_state_dist_weighted_by_certainty():
    """Higher-certainty nodes should have higher initial probability."""
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="high", type="object", certainty=0.9))
    kg.add_node(KGNode(id="low", type="object", certainty=0.1))
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["observe"])
    dist = env.initial_state_dist()
    samples = [dist.sample()[0] for _ in range(200)]
    high_count = samples.count("high")
    low_count = samples.count("low")
    assert high_count > low_count
