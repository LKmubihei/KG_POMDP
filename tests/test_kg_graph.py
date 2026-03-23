import pytest
import networkx as nx
from kg_adapt.kg.graph import KGNode, KGEdge, KnowledgeGraph
from kg_adapt.env.observation import Observation
from kg_adapt.tagger.human_schema import HumanSchema


def test_kg_node_creation():
    node = KGNode(
        id="cup_01",
        type="object",
        attributes={"color": "red", "weight": 0.3},
        certainty=0.9
    )
    assert node.id == "cup_01"
    assert node.type == "object"
    assert node.certainty == 0.9


def test_kg_node_invalid_certainty():
    with pytest.raises(ValueError, match="certainty must be in"):
        KGNode(id="bad", type="object", certainty=1.5)


def test_kg_edge_creation():
    edge = KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.95, source="observed")
    assert edge.src == "cup_01"
    assert edge.relation == "on"
    assert edge.weight == 0.95


def test_kg_edge_invalid_weight():
    with pytest.raises(ValueError, match="weight must be in"):
        KGEdge(src="a", dst="b", relation="on", weight=-0.1)


def test_knowledge_graph_init():
    kg = KnowledgeGraph()
    assert isinstance(kg.graph, nx.DiGraph)
    assert len(kg.graph.nodes) == 0


def test_knowledge_graph_add_node():
    kg = KnowledgeGraph()
    node = KGNode(id="cup_01", type="object", certainty=0.9)
    kg.add_node(node)
    assert kg.get_node("cup_01") == node
    assert "cup_01" in kg.graph.nodes


def test_knowledge_graph_add_edge():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    edge = KGEdge(src="cup_01", dst="table_01", relation="on")
    kg.add_edge(edge)
    edges = kg.get_edges("cup_01")
    assert len(edges) == 1
    assert edges[0].relation == "on"


def test_get_edges_filters_by_dst():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_node(KGNode(id="shelf_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on"))
    kg.add_edge(KGEdge(src="cup_01", dst="shelf_01", relation="near"))
    assert len(kg.get_edges("cup_01", dst="table_01")) == 1
    assert len(kg.get_edges("cup_01")) == 2


def test_kg_update_reinforces_observed_edge():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on",
                        weight=0.5, source="inferred_llm"))

    obs = Observation(success=True, state={"on": [("cup_01", "table_01")]})
    kg.update(obs)

    edges = kg.get_edges("cup_01", "table_01")
    assert edges[0].memory_confidence > 0.9
    assert edges[0].weight == edges[0].memory_confidence
    assert edges[0].source == "observed"


def test_kg_update_downweights_unobserved_inferred_edges():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="shelf_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="shelf_01", relation="on",
                        weight=0.8, source="inferred_kg"))

    obs = Observation(success=True, state={"on": []})
    kg.update(obs)

    edges = kg.get_edges("cup_01", "shelf_01")
    assert edges[0].weight == pytest.approx(0.65)  # 0.5 + (0.8 - 0.5) * 0.5


def test_kg_update_skips_failed_observation():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on",
                        weight=0.5, source="inferred_llm"))

    obs = Observation(success=False, state={})
    kg.update(obs)

    edges = kg.get_edges("cup_01", "table_01")
    assert edges[0].weight == 0.5


def test_kg_update_applies_write_through_locations():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="plate_01", type="object", attributes={"category": "Plate"}))
    kg.add_node(KGNode(id="counter_01", type="location", attributes={"category": "CounterTop"}))
    kg.add_node(KGNode(id="table_01", type="location", attributes={"category": "DiningTable"}))
    kg.add_edge(KGEdge(src="plate_01", dst="counter_01", relation="on", weight=0.85, source="inferred_kg"))

    obs = Observation(
        success=True,
        state={},
        metadata={
            "write_through_locations": [
                {"src": "plate_01", "dst": "table_01", "relation": "on", "confidence": 1.0}
            ]
        },
    )
    kg.update(obs)

    best_edge, score = kg.best_location("plate_01")
    assert best_edge is not None
    assert best_edge.dst == "table_01"
    assert score > 0.9
    stale_edge = kg.get_edges("plate_01", "counter_01")[0]
    assert stale_edge.memory_confidence < score


def test_knowledge_graph_build_returns_instance(tmp_path):
    pred_file = tmp_path / "predicates.yaml"
    pred_file.write_text("deterministic_candidates:\n  - on\n  - in\n")
    const_file = tmp_path / "constraints.yaml"
    const_file.write_text("always_uncertain:\n  - holding\n")
    schema = HumanSchema.load(str(pred_file), str(const_file))

    kg = KnowledgeGraph.build(task="make_tea", human_schema=schema)
    assert isinstance(kg, KnowledgeGraph)


def test_knowledge_graph_query_subgraph():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    subgraph = kg.query_subgraph("make_tea")
    assert isinstance(subgraph, nx.DiGraph)


def test_decay_on_new_task_reduces_weight():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="apple", type="object"))
    kg.add_node(KGNode(id="kitchen", type="location"))
    kg.add_edge(KGEdge(src="apple", dst="kitchen", relation="on",
                       weight=1.0, source="observed", last_observed_task=0))

    kg.decay_on_new_task(lambda_=0.9)  # task 1 → memory_conf → 0.95
    edge = kg.get_edges("apple")[0]
    assert abs(edge.memory_confidence - 0.95) < 1e-6

    kg.decay_on_new_task(lambda_=0.9)  # task 2 → memory_conf → 0.905
    edge = kg.get_edges("apple")[0]
    assert abs(edge.memory_confidence - 0.905) < 1e-6


def test_decay_resets_after_observation():
    """After re-observing an edge, weight returns to 1.0 and staleness resets."""
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="apple", type="object"))
    kg.add_node(KGNode(id="kitchen", type="location"))
    kg.add_edge(KGEdge(src="apple", dst="kitchen", relation="on",
                       weight=1.0, source="observed", last_observed_task=0))

    kg.decay_on_new_task(lambda_=0.9)  # task 1, weight=0.9
    kg.decay_on_new_task(lambda_=0.9)  # task 2, weight=0.81

    # Re-observe: confidence recovers strongly and last_observed_task = 2
    obs = type("Obs", (), {
        "success": True,
        "state": {"on": [("apple", "kitchen")]},
        "metadata": {},
    })()
    kg.update(obs)
    edge = kg.get_edges("apple")[0]
    assert edge.memory_confidence > 0.94
    assert edge.last_observed_task == 2


def test_staleness_factor():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="apple", type="object"))
    kg.add_node(KGNode(id="kitchen", type="location"))
    kg.add_edge(KGEdge(src="apple", dst="kitchen", relation="on",
                       weight=1.0, source="observed", last_observed_task=0))

    assert abs(kg.staleness("apple") - 1.0) < 1e-6  # no decay yet

    kg.decay_on_new_task(lambda_=0.9)  # conf → 0.95
    assert abs(kg.staleness("apple") - 0.95) < 1e-6

    kg.decay_on_new_task(lambda_=0.9)  # conf → 0.905
    assert abs(kg.staleness("apple") - 0.905) < 1e-6


def test_staleness_drives_d_to_u_downgrade():
    """High staleness should lower certainty below theta, triggering U label."""
    from kg_adapt.tagger.predicate_tag import PredicateTag
    from kg_adapt.tagger.system_validator import SystemValidator
    from kg_adapt.tagger.human_schema import HumanSchema
    import tempfile, os

    with tempfile.TemporaryDirectory() as tmp:
        pred = os.path.join(tmp, "p.yaml")
        const = os.path.join(tmp, "c.yaml")
        open(pred, "w").write("deterministic_candidates:\n  - 'on'\n")
        open(const, "w").write("always_uncertain:\n  - holding\n")
        schema = HumanSchema.load(pred, const)

    validator = SystemValidator(schema)
    tag = PredicateTag(name="on", certainty=0.9, source="llm")

    # Fresh knowledge: certainty stays high
    validator.recalibrate(tag, staleness=1.0)
    assert tag.label == "D"

    # Stale knowledge (5 tasks, lambda=0.9 → 0.9^5 ≈ 0.59): certainty drops
    tag.certainty = 0.9
    tag.source = "llm"
    validator.recalibrate(tag, staleness=0.9 ** 5)
    assert tag.label == "U"


def test_best_location_prefers_high_score():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="mug", type="object", attributes={"category": "Mug"}))
    kg.add_node(KGNode(id="cabinet", type="location"))
    kg.add_node(KGNode(id="table", type="location"))
    kg.add_edge(KGEdge(src="mug", dst="cabinet", relation="in", weight=0.85, source="observed"))
    kg.add_edge(KGEdge(src="mug", dst="table", relation="on", weight=0.5, source="inferred_llm"))

    edge, score = kg.best_location("mug")
    assert edge is not None
    assert edge.dst == "cabinet"
    assert score > 0.8


def test_penalize_location_demotes_score_and_tracks_failure():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="remote", type="object", attributes={"category": "RemoteControl"}))
    kg.add_node(KGNode(id="sofa", type="location"))
    kg.add_edge(KGEdge(src="remote", dst="sofa", relation="on", weight=0.9, source="observed"))

    before = kg.location_score("remote", "sofa", "on")
    kg.start_new_task()
    kg.penalize_location("remote", "sofa", relation="on", factor=0.2)
    after = kg.location_score("remote", "sofa", "on")
    edge = kg.get_edges("remote", "sofa")[0]

    assert after < before
    assert edge.times_failed == 1
    assert edge.last_failed_task == kg._current_task


def test_memory_confidence_persists_across_save_load(tmp_path):
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="knife", type="object", attributes={"category": "Knife"}))
    kg.add_node(KGNode(id="drawer", type="location"))
    kg.add_edge(KGEdge(src="knife", dst="drawer", relation="in", weight=0.8, source="observed"))
    kg.start_new_task(lambda_=0.9)
    kg.penalize_location("knife", "drawer", relation="in", factor=0.2)

    path = tmp_path / "kg.json"
    kg.save(str(path))
    loaded = KnowledgeGraph.load(str(path))
    edge = loaded.get_edges("knife", "drawer")[0]

    assert edge.memory_confidence == pytest.approx(kg.get_edges("knife", "drawer")[0].memory_confidence)
    assert edge.evidence_alpha == pytest.approx(kg.get_edges("knife", "drawer")[0].evidence_alpha)
    assert edge.evidence_beta == pytest.approx(kg.get_edges("knife", "drawer")[0].evidence_beta)
