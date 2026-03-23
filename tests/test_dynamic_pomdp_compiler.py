from __future__ import annotations

from unittest.mock import MagicMock

from kg_adapt.kg.graph import KGEdge, KGNode, KnowledgeGraph
from kg_adapt.perception.observation_calibrator import ObservationCalibrator
from kg_adapt.planner.dynamic_pomdp_compiler import (
    DynamicPOMDPCompiler,
    SearchContext,
)
from kg_adapt.planner.dynamic_search_pomdp import DynamicSearchPOMDP
from kg_adapt.planner.pomdp_planner import POMDPPlanner
from kg_adapt.search.dynamic_search_backend import DynamicSearchBackend
from kg_adapt.env.observation import Observation


def _make_room_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_node(KGNode("1", "location", {"category": "room", "subtype": "room", "room_type": "Kitchen"}))
    kg.add_node(KGNode("2", "location", {"category": "room", "subtype": "room", "room_type": "Bedroom"}))
    return kg


def _make_anchor_kg() -> KnowledgeGraph:
    kg = _make_room_kg()
    kg.add_node(KGNode("99", "object", {"category": "Apple", "subtype": "object"}))
    kg.add_node(KGNode("10", "location", {"category": "CounterTop", "subtype": "receptacle"}))
    kg.add_node(KGNode("11", "location", {"category": "Drawer", "subtype": "receptacle"}))
    kg.add_edge(KGEdge(src="99", dst="10", relation="on", weight=0.75, source="observed"))
    kg.add_edge(KGEdge(src="99", dst="11", relation="in", weight=0.55, source="observed"))
    return kg


# ---------------------------------------------------------------------------
# Compiler: no KG candidates → empty CompiledPOMDP
# ---------------------------------------------------------------------------

def test_compiler_returns_empty_when_no_anchor_candidates():
    """When the KG has no anchor candidates, compile() returns an empty POMDP.

    Room discovery is a sequential walk at agent level, not a POMDP decision.
    The MOMDP only models residual uncertainty over *known* anchors.
    """
    kg = _make_room_kg()  # room nodes only, no anchor edges for object 99
    compiler = DynamicPOMDPCompiler()
    ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        max_candidate_states=4,
    )
    compiled = compiler.compile(kg, ctx, env=MagicMock())
    assert compiled.state_ids == []
    assert compiled.action_ids == []
    assert compiled.level == "anchor"


# ---------------------------------------------------------------------------
# Compiler: anchor-level with KG candidates
# ---------------------------------------------------------------------------

def test_compiler_builds_anchor_level_pomdp_from_memory_candidates():
    kg = _make_anchor_kg()
    compiler = DynamicPOMDPCompiler()
    ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        max_candidate_states=4,
    )
    compiled = compiler.compile(kg, ctx, env=MagicMock())
    assert compiled.level == "anchor"
    assert "10" in compiled.state_ids
    assert "11" in compiled.state_ids
    # Drawer is a container → open_container action
    assert any(a.startswith("open_container::11") for a in compiled.action_ids)
    # CounterTop → inspect_anchor action
    assert any(a.startswith("inspect_anchor::10") for a in compiled.action_ids)
    # abort_local must always be present
    assert DynamicPOMDPCompiler.ABORT_ACTION in compiled.action_ids
    # out_of_support must be in state space
    assert DynamicPOMDPCompiler.OUT_OF_SUPPORT in compiled.state_ids
    # Higher-weight anchor gets higher initial belief
    assert compiled.initial_belief["10"] > compiled.initial_belief["11"]


def test_compiler_uses_union_of_memory_and_semantic_anchor_support():
    kg = _make_room_kg()
    kg.add_node(KGNode("99", "object", {"category": "Apple", "subtype": "object"}))
    kg.add_node(KGNode("10", "location", {"category": "CounterTop", "subtype": "receptacle"}))
    kg.add_node(KGNode("11", "location", {"category": "Drawer", "subtype": "receptacle"}))
    kg.add_node(KGNode("12", "location", {"category": "DiningTable", "subtype": "receptacle"}))
    kg.add_edge(KGEdge(src="99", dst="10", relation="on", weight=0.75, source="observed"))

    compiler = DynamicPOMDPCompiler()
    ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        semantic_anchor_prior={"10": 0.2, "11": 0.5, "12": 0.3},
        max_candidate_states=8,
    )

    compiled = compiler.compile(kg, ctx, env=MagicMock())

    assert "10" in compiled.state_ids
    assert "11" in compiled.state_ids
    assert "12" in compiled.state_ids


def test_compiler_prunes_failed_anchors():
    kg = _make_anchor_kg()
    compiler = DynamicPOMDPCompiler()
    ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        failed_anchor_ids=["11"],
        max_candidate_states=4,
    )
    compiled = compiler.compile(kg, ctx, env=MagicMock())
    assert compiled.level == "anchor"
    assert "11" not in compiled.state_ids
    assert "10" in compiled.state_ids


def test_compiler_skips_room_nodes_as_anchor_candidates():
    """Room nodes in KG candidate list must not become POMDP actions."""
    kg = _make_room_kg()
    kg.add_node(KGNode("99", "object", {"category": "Apple", "subtype": "object"}))
    # Add edge directly to a room node (should be skipped)
    kg.add_edge(KGEdge(src="99", dst="1", relation="in", weight=0.9, source="observed"))
    compiler = DynamicPOMDPCompiler()
    ctx = SearchContext(object_id="99", object_category="Apple", max_candidate_states=4)
    compiled = compiler.compile(kg, ctx, env=MagicMock())
    # Room node is skipped entirely → no residual anchor POMDP is produced.
    assert compiled.state_ids == []
    assert compiled.action_ids == []


def test_out_of_support_belief_sums_to_one():
    kg = _make_anchor_kg()
    compiler = DynamicPOMDPCompiler()
    ctx = SearchContext(object_id="99", object_category="Apple", max_candidate_states=4)
    compiled = compiler.compile(kg, ctx, env=MagicMock())
    total = sum(compiled.initial_belief.values())
    assert abs(total - 1.0) < 1e-6
    assert compiled.initial_belief[DynamicPOMDPCompiler.OUT_OF_SUPPORT] > 0.0


def test_memory_backed_compile_uses_smaller_out_of_support_mass_than_semantic_only():
    compiler = DynamicPOMDPCompiler()

    memory_kg = _make_anchor_kg()
    memory_ctx = SearchContext(object_id="99", object_category="Apple", max_candidate_states=4)
    memory_compiled = compiler.compile(memory_kg, memory_ctx, env=MagicMock())

    semantic_kg = _make_room_kg()
    semantic_kg.add_node(KGNode("10", "location", {"category": "CounterTop", "subtype": "receptacle"}))
    semantic_kg.add_node(KGNode("11", "location", {"category": "Drawer", "subtype": "receptacle"}))
    semantic_ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        semantic_anchor_prior={"10": 0.7, "11": 0.3},
        max_candidate_states=4,
    )
    semantic_compiled = compiler.compile(semantic_kg, semantic_ctx, env=MagicMock())

    assert (
        memory_compiled.initial_belief[DynamicPOMDPCompiler.OUT_OF_SUPPORT]
        < semantic_compiled.initial_belief[DynamicPOMDPCompiler.OUT_OF_SUPPORT]
    )


def test_compiler_builds_anchor_pomdp_from_semantic_anchor_prior_without_memory():
    kg = _make_room_kg()
    kg.add_node(KGNode("10", "location", {"category": "CounterTop", "subtype": "receptacle"}))
    kg.add_node(KGNode("11", "location", {"category": "Drawer", "subtype": "receptacle"}))
    compiler = DynamicPOMDPCompiler()
    ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        semantic_anchor_prior={"10": 0.7, "11": 0.3},
        max_candidate_states=4,
    )
    compiled = compiler.compile(kg, ctx, env=MagicMock())
    assert compiled.level == "anchor"
    assert "10" in compiled.state_ids
    assert "11" in compiled.state_ids
    assert any(a.startswith("inspect_anchor::10") for a in compiled.action_ids)
    assert any(a.startswith("open_container::11") for a in compiled.action_ids)
    assert compiled.initial_belief["10"] > compiled.initial_belief["11"]


# ---------------------------------------------------------------------------
# Observation model
# ---------------------------------------------------------------------------

def test_observation_model_has_false_positive_mass_for_wrong_anchor():
    """Even for the wrong anchor state, p(obs > 'none') > 0 (false positives)."""
    kg = _make_anchor_kg()
    compiler = DynamicPOMDPCompiler()
    compiled = compiler.compile(
        kg,
        SearchContext(object_id="99", object_category="Apple", max_candidate_states=4),
        env=MagicMock(),
    )
    calibrator = ObservationCalibrator()
    pomdp = DynamicSearchPOMDP(compiled, calibrator=calibrator)

    obs_model = pomdp.observation_model(next_state="11", action="inspect_anchor::10")
    probs = obs_model.probability(["none", "very_low", "low", "medium", "high"])

    assert probs[0] < 1.0
    assert probs[1:].sum() > 0.0


def test_calibrator_differs_by_action_type():
    calibrator = ObservationCalibrator()
    inspect_dist = calibrator.observation_distribution(
        target_present=True,
        action_type="inspect_anchor",
        detectability=0.7,
    )
    open_dist = calibrator.observation_distribution(
        target_present=True,
        action_type="open_container",
        detectability=0.7,
    )
    assert open_dist["high"] > inspect_dist["high"]


# ---------------------------------------------------------------------------
# Backend: anchor-level search
# ---------------------------------------------------------------------------

def test_dynamic_search_backend_finds_object_at_second_anchor():
    """Backend inspects anchor 10 (miss), then opens container 11 (found)."""
    kg = _make_anchor_kg()
    compiler = DynamicPOMDPCompiler()
    planner = MagicMock()
    action_iter = iter(["inspect_anchor::10", "open_container::11"])
    planner.solve.side_effect = (
        lambda belief, pomdp=None, n_simulations=None: (
            lambda _b, _a=next(action_iter): _a
        )
    )
    backend = DynamicSearchBackend(
        compiler=compiler,
        planner=planner,
        calibrator=ObservationCalibrator(),
        n_simulations=5,
        max_steps=5,
    )
    ctx = SearchContext(object_id="99", object_category="Apple", max_candidate_states=4)

    found_ids: set = set()

    def _execute(action):
        if action and action.get("action") in {"InspectObject", "OpenObject"}:
            found_ids.add(action.get("object"))
        return Observation(success=True, state={})

    env = MagicMock()
    env.execute.side_effect = _execute
    env.get_current_room_id.return_value = "1"
    env.get_open_containers.return_value = set()

    # Object found after visiting both anchor 10 and 11
    result = backend.search(
        ctx=ctx,
        env=env,
        kg=kg,
        found_check=lambda: len(found_ids) >= 2,
    )
    assert result.success is True
    assert result.n_actions >= 2


def test_dynamic_search_backend_writes_negative_anchor_evidence():
    kg = _make_room_kg()
    kg.add_node(KGNode("99", "object", {"category": "Apple", "subtype": "object"}))
    kg.add_node(KGNode("10", "location", {"category": "Shelf", "subtype": "receptacle"}))
    kg.add_edge(KGEdge(src="99", dst="10", relation="on", weight=0.7, source="observed"))

    compiler = DynamicPOMDPCompiler()
    planner = MagicMock()
    planner.solve.return_value = lambda _belief: "inspect_anchor::10"
    backend = DynamicSearchBackend(
        compiler=compiler,
        planner=planner,
        calibrator=ObservationCalibrator(),
        n_simulations=20,
        max_steps=2,
    )
    ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        max_candidate_states=4,
    )

    env = MagicMock()
    env.execute.return_value = Observation(success=True, state={})
    env.get_current_room_id.return_value = "1"
    env.get_open_containers.return_value = set()

    before = kg.location_score("99", "10", "on")
    result = backend.search(
        ctx=ctx,
        env=env,
        kg=kg,
        found_check=lambda: False,
    )
    after = kg.location_score("99", "10", "on")

    assert result.success is False
    assert result.n_actions == 2
    assert ctx.anchor_miss_counts["10"] == 2
    assert "10" in ctx.failed_anchor_ids
    assert after < before


def test_dynamic_search_backend_does_not_prune_countertop_after_single_miss():
    kg = _make_room_kg()
    kg.add_node(KGNode("99", "object", {"category": "Apple", "subtype": "object"}))
    kg.add_node(KGNode("10", "location", {"category": "CounterTop", "subtype": "receptacle"}))
    kg.add_edge(KGEdge(src="99", dst="10", relation="on", weight=0.7, source="observed"))

    compiler = DynamicPOMDPCompiler()
    planner = MagicMock()
    planner.solve.return_value = lambda _belief: "inspect_anchor::10"
    backend = DynamicSearchBackend(
        compiler=compiler,
        planner=planner,
        calibrator=ObservationCalibrator(),
        n_simulations=20,
        max_steps=1,
    )
    ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        max_candidate_states=4,
    )

    env = MagicMock()
    env.execute.return_value = Observation(success=True, state={})
    env.get_current_room_id.return_value = "1"
    env.get_open_containers.return_value = set()

    result = backend.search(
        ctx=ctx,
        env=env,
        kg=kg,
        found_check=lambda: False,
    )

    assert result.success is False
    assert ctx.anchor_miss_counts["10"] == 1
    assert "10" not in ctx.failed_anchor_ids


def test_dynamic_search_backend_returns_failure_when_no_candidates():
    """When there are no KG anchor candidates, backend returns failure immediately."""
    kg = _make_room_kg()  # no anchor edges
    compiler = DynamicPOMDPCompiler()
    backend = DynamicSearchBackend(
        compiler=compiler,
        planner=POMDPPlanner(),
        calibrator=ObservationCalibrator(),
        n_simulations=10,
        max_steps=5,
    )
    ctx = SearchContext(object_id="99", object_category="Apple", max_candidate_states=4)
    env = MagicMock()

    result = backend.search(ctx=ctx, env=env, kg=kg, found_check=lambda: False)
    assert result.success is False
    env.execute.assert_not_called()


def test_dynamic_search_backend_stops_when_distance_budget_exceeded():
    kg = _make_room_kg()
    kg.add_node(KGNode("99", "object", {"category": "Apple", "subtype": "object"}))
    kg.add_node(KGNode("10", "location", {"category": "CounterTop", "subtype": "receptacle"}))
    kg.add_node(KGNode("11", "location", {"category": "CounterTop", "subtype": "receptacle"}))
    kg.add_edge(KGEdge(src="99", dst="10", relation="on", weight=0.7, source="observed"))
    kg.add_edge(KGEdge(src="99", dst="11", relation="on", weight=0.6, source="observed"))

    compiler = DynamicPOMDPCompiler()
    planner = MagicMock()
    planner.solve.return_value = lambda _belief: "inspect_anchor::10"
    backend = DynamicSearchBackend(
        compiler=compiler,
        planner=planner,
        calibrator=ObservationCalibrator(),
        n_simulations=10,
        max_steps=5,
    )
    ctx = SearchContext(
        object_id="99",
        object_category="Apple",
        max_candidate_states=4,
        max_cumulative_distance_m=5.0,
    )

    env = MagicMock()
    env.execute.return_value = Observation(success=True, state={})
    env.get_current_room_id.return_value = "1"
    env.get_open_containers.return_value = set()
    env.get_total_distance.side_effect = [0.0, 0.0, 5.0, 5.0]

    result = backend.search(ctx=ctx, env=env, kg=kg, found_check=lambda: False)

    assert result.success is False
    assert result.n_actions == 1
    assert any(item.get("action_type") == "distance_budget" for item in result.trace)


def test_dynamic_search_backend_does_not_abort_before_any_real_action():
    kg = _make_anchor_kg()
    compiler = DynamicPOMDPCompiler()
    planner = MagicMock()
    planner.solve.return_value = lambda _belief: DynamicPOMDPCompiler.ABORT_ACTION
    backend = DynamicSearchBackend(
        compiler=compiler,
        planner=planner,
        calibrator=ObservationCalibrator(),
        n_simulations=10,
        max_steps=2,
    )
    ctx = SearchContext(object_id="99", object_category="Apple", max_candidate_states=4)

    env = MagicMock()
    env.execute.return_value = Observation(success=True, state={})
    env.get_current_room_id.return_value = "1"
    env.get_open_containers.return_value = set()

    result = backend.search(ctx=ctx, env=env, kg=kg, found_check=lambda: False)

    assert result.success is False
    assert result.n_actions >= 1
    env.execute.assert_called()
