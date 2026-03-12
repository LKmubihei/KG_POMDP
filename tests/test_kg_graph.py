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
    assert edges[0].weight == 1.0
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
    assert edges[0].weight == pytest.approx(0.4)  # 0.8 * 0.5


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
