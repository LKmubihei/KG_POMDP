import pytest
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.kg.belief_prior import KGBeliefPrior


def _make_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_node(KGNode(id="shelf_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.7))
    kg.add_edge(KGEdge(src="cup_01", dst="shelf_01", relation="on", weight=0.3))
    return kg


def test_belief_prior_sums_to_one():
    kg = _make_kg()
    prior = KGBeliefPrior(kg)
    dist = prior.get_prior("cup_01", "on")
    assert abs(sum(dist.values()) - 1.0) < 1e-6


def test_belief_prior_proportional_to_weights():
    kg = _make_kg()
    prior = KGBeliefPrior(kg)
    dist = prior.get_prior("cup_01", "on")
    assert dist["table_01"] == pytest.approx(0.7)
    assert dist["shelf_01"] == pytest.approx(0.3)


def test_belief_prior_empty_for_unknown_object():
    kg = KnowledgeGraph()
    prior = KGBeliefPrior(kg)
    dist = prior.get_prior("unknown_obj", "on")
    assert dist == {}


def test_belief_prior_state_prior():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object", certainty=0.8))
    prior = KGBeliefPrior(kg)
    state_dist = prior.get_state_prior("open", ["cup_01"])
    assert state_dist["cup_01"] == pytest.approx(0.8)


def test_belief_prior_unknown_node_gets_uniform():
    kg = KnowledgeGraph()
    prior = KGBeliefPrior(kg)
    state_dist = prior.get_state_prior("open", ["unknown_obj"])
    assert state_dist["unknown_obj"] == pytest.approx(0.5)
