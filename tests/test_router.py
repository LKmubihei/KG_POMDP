from kg_adapt.kg.graph import KGEdge, KGNode, KnowledgeGraph
from kg_adapt.planner.task_graph import TaskStep
from kg_adapt.routing.certainty_router import CertaintyRouter
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag


def _make_schema() -> HumanSchema:
    return HumanSchema(
        deterministic_candidates=["on", "in"],
        always_uncertain=["holding"],
        ontology={},
    )


def test_router_prefers_direct_when_memory_is_confident():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup", type="object", attributes={"category": "Cup"}))
    kg.add_node(KGNode(id="table", type="location"))
    kg.add_edge(KGEdge(src="cup", dst="table", relation="on", weight=0.92, source="observed"))

    router = CertaintyRouter(kg, _make_schema())
    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup,table)"],
        tag=PredicateTag(name="on", certainty=0.0),
    )
    decision = router.decide(step)
    assert decision.mode == "direct"
    assert decision.reason == "confident_memory"


def test_router_prefers_search_when_memory_is_ambiguous():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="book", type="object", attributes={"category": "Book"}))
    kg.add_node(KGNode(id="desk", type="location"))
    kg.add_node(KGNode(id="shelf", type="location"))
    kg.add_edge(KGEdge(src="book", dst="desk", relation="on", weight=0.82, source="observed"))
    kg.add_edge(KGEdge(src="book", dst="shelf", relation="on", weight=0.75, source="observed"))

    router = CertaintyRouter(kg, _make_schema(), direct_score_threshold=0.7, direct_margin_threshold=0.15)
    step = TaskStep(
        id="move_book",
        goal_conditions=["on(book,desk)"],
        tag=PredicateTag(name="on", certainty=0.0),
    )
    decision = router.decide(step)
    assert decision.mode == "search"
    assert decision.reason == "ambiguous_memory"
