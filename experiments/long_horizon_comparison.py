"""Long-horizon task comparison: KG-ADAPT ablation study on real EPoG scenes.

Five methods on the same scene(s), same task, same metrics:
  1. KG-ADAPT   — persistent KG + LLM prior + adaptive D/U + POMDP search (ours)
  2. No-LLM     — persistent KG + random prior + adaptive D/U + POMDP search
                  [ablates LLM semantic prior]
  3. Heuristic  — persistent KG + LLM prior + adaptive D/U + heuristic greedy search
                  [ablates POMDP necessity]
  4. No-D       — persistent KG + LLM prior + all U-steps + POMDP search
                  [ablates D/U routing distinction]

  Legacy / upper-bound methods (still runnable via --methods):
  5. Oracle     — full KG (all object locations known); upper bound
  6. EPoG-LLM / EPoG-Expert — external EPoG baselines

  KG persistence ablation (New-KG: fresh KG each task) is tested in
  multi_task_scene.py, where the cross-task benefit of persistence is visible.

Metrics per run:
  completed, outer_steps, rooms_visited, n_d_steps, n_u_steps, elapsed_s

Usage:
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/long_horizon_comparison.py \\
        [--task prepare_breakfast] [--scenes 4,69,134] [--data-dir data/task]

    # With real LLM:
    DEEPSEEK_API_KEY=sk-... DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/long_horizon_comparison.py --real-llm
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Show agent-level INFO so room-search decisions are visible when debugging
logging.getLogger("kg_adapt.agent").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Semantic priors for mock LLM room ranking
# (mirrors llm_prior_comparison.py)
# ---------------------------------------------------------------------------

SEMANTIC_ORDER: Dict[str, List[str]] = {
    "Apple":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Bread":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Fork":         ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Plate":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Knife":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Cup":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Mug":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Kettle":       ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "AlarmClock":   ["Bedroom", "Kitchen", "LivingRoom", "Bathroom"],
    "Book":         ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "Laptop":       ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "Pencil":       ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "RemoteControl":["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "SoapBottle":   ["Bathroom", "Kitchen", "Bedroom", "LivingRoom"],
    "Cloth":        ["Bathroom", "Bedroom", "Kitchen", "LivingRoom"],
}


def _make_semantic_mock_llm() -> Any:
    """Mock LLM that returns semantically-correct room rankings."""
    mock = MagicMock()

    def _create(**kwargs):
        messages = kwargs.get("messages", [])
        system_content = messages[0]["content"] if messages else ""
        # User message carries the object category and available rooms/anchors
        user_content = messages[1]["content"] if len(messages) > 1 else ""

        # Room-ranking call: detected by "Available rooms:" in user message
        if "Available rooms:" in user_content:
            obj_cat = "unknown"
            for line in user_content.split("\n"):
                if "'" in line and ("find" in line.lower() or "object" in line.lower()):
                    parts = line.split("'")
                    if len(parts) >= 2:
                        obj_cat = parts[1]
                        break
            ranked = SEMANTIC_ORDER.get(obj_cat, [])
            available: List[str] = []
            try:
                after = user_content.split("Available rooms:")[1].split("\n")[0].strip()
                available = json.loads(after)
            except Exception:
                pass
            if available:
                ordered = [r for r in ranked if r in available]
                remaining = [r for r in available if r not in ordered]
                ranked = ordered + remaining
            resp = MagicMock()
            resp.choices[0].message.content = json.dumps(ranked)
            return resp
        # Annotation call: mock LLM does NOT annotate certainty — only real LLM
        # should override the KG-edge heuristic labels. Return empty list so
        # LLMAnnotator skips all predicates (no fallback override).
        if "Predicates to annotate" in user_content or "Predicates to annotate" in system_content:
            resp = MagicMock()
            resp.choices[0].message.content = "[]"
            return resp
        # Fallback (anchor ranking, etc.) — return empty list so agent uses
        # original KG order rather than a fabricated ranking.
        resp = MagicMock()
        resp.choices[0].message.content = "[]"
        return resp

    mock.chat.completions.create.side_effect = _create
    return mock


# ---------------------------------------------------------------------------
# Task graph builders
# ---------------------------------------------------------------------------

def _extract_goal_relations(task_dir: str, scene_id: int) -> List[tuple]:
    """Diff start vs goal SceneGraph → list of (child_id, rel, parent_id)."""
    from epog.envs.graph import SceneGraph
    scene_sub = os.path.join(task_dir, f"scene_{scene_id}")
    with open(os.path.join(scene_sub, f"{scene_id}_scene.json")) as f:
        scene = json.load(f)
    start_g = SceneGraph("start", scene, scene_sub, file_name=f"{scene_id}_start.json")
    goal_g  = SceneGraph("goal",  scene, scene_sub, file_name=f"{scene_id}_goal.json")
    return [
        (cid, ge.relation_type, ge.parent_id)
        for cid, ge in goal_g.edge_dict.items()
        if cid in start_g.edge_dict and start_g.edge_dict[cid].parent_id != ge.parent_id
    ]


def _build_task_graph(relations: List[tuple], kg: Any,
                      force_label: Optional[str] = None) -> Any:
    """Build TaskGraph from goal-relation tuples.

    force_label: 'D' → all steps deterministic (Partial-PDDL baseline)
                 'U' → all steps uncertain (U-only baseline)
                 None → adaptive: D if child location known in KG, else U
    """
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag

    steps = []
    for i, (cid, rel, pid) in enumerate(relations):
        cid_s, pid_s = str(cid), str(pid)
        if force_label == "D":
            certainty = 1.0
            route_policy = "direct"
        elif force_label == "U":
            certainty = 0.0
            route_policy = "search"
        else:
            # KG-ADAPT / No-LLM: adaptive based on partial KG
            child_known = bool(kg.get_edges(cid_s)) if kg is not None else False
            certainty = 1.0 if child_known else 0.0
            route_policy = "auto"
        tag = PredicateTag(name=rel, certainty=certainty)
        steps.append(TaskStep(
            id=f"s{i}_{rel}_{cid_s}_{pid_s}",
            goal_conditions=[f"{rel}({cid_s},{pid_s})"],
            tag=tag,
            route_policy=route_policy,
        ))
    return TaskGraph(steps=steps)


def _build_schema() -> Any:
    from kg_adapt.tagger.human_schema import HumanSchema
    return HumanSchema(
        deterministic_candidates=["on", "in", "near"],
        always_uncertain=[],
        ontology={},
    )


# ---------------------------------------------------------------------------
# Per-method runner
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    method: str
    task: str
    scene_id: int
    completed: bool
    outer_steps: int
    rooms_visited: int
    distance_m: float
    n_d_steps: int
    n_u_steps: int
    n_goals: int
    elapsed_s: float
    controller_steps: int = 0
    llm_calls: int = 0
    plan_time_s: float = 0.0
    failed_steps: List[str] = field(default_factory=list)
    error: str = ""


def run_method(task_dir: str, scene_id: int, method: str,
               llm_client: Optional[Any] = None,
               llm_model: str = "gpt-5",
               partial_kg: bool = False,
               use_detic: bool = False,
               detic_score_thresh: float = 0.15,
               max_controller_steps: Optional[int] = None,
               max_action_budget: Optional[int] = 4) -> RunResult:
    """Run one method on one scene and return metrics.

    All non-Oracle methods start from the same KG (rooms + receptacles, no object
    locations pre-known), controlled by ``partial_kg`` for partial-KG experiments.
    The only differences are routing policy, LLM use, and search algorithm.

    Primary ablation methods
    ------------------------
    "KG-ADAPT"   : persistent KG + adaptive D/U + LLM prior + POMDP search  (ours)
    "No-LLM"     : persistent KG + adaptive D/U + random prior + POMDP search
                   [ablates LLM semantic prior]
    "Heuristic"  : persistent KG + adaptive D/U + LLM prior + heuristic greedy search
                   [ablates POMDP necessity; visits anchors in LLM-ranked order]
    "No-D"       : persistent KG + all U-steps + LLM prior + POMDP search
                   [ablates D/U routing distinction; everything goes through POMDP]

    Legacy / upper-bound methods
    ----------------------------
    "Oracle"       : full KG (all locations known) — upper bound
    "Partial-PDDL" : all steps forced D, no D→U fallback
    "D-only"       : all steps forced D with heuristic search (legacy)
    "U-only"       : all steps forced U, no LLM (legacy)
    "Search-only"  : all steps forced U, heuristic, no LLM (legacy)
    "POMDP-only"   : all steps forced U, POMDP + LLM (legacy alias for No-D)
    "EPoG-LLM"     : EPoG external baseline with LLM
    "EPoG-Expert"  : EPoG external baseline with rule-based planning

    KG persistence ablation (New-KG) is evaluated in multi_task_scene.py.
    """
    if method in ("EPoG-LLM", "EPoG-Expert"):
        return run_epog_baseline(
            task_dir=task_dir,
            scene_id=scene_id,
            method=method,
            llm_client=llm_client,
            llm_model=llm_model,
            use_detic=use_detic,
            detic_score_thresh=detic_score_thresh,
            max_controller_steps=max_controller_steps,
            max_action_budget=max_action_budget,
        )

    from kg_adapt.env.ai2thor_env import AI2THOREnv
    from kg_adapt.agent import KGAdaptAgent

    task = os.path.basename(task_dir)
    env = AI2THOREnv(
        file_dir=task_dir,
        scene_id=scene_id,
        use_detic=use_detic,
        detic_score_thresh=detic_score_thresh,
        max_controller_steps=max_controller_steps,
    )
    try:
        env.reset()

        # Choose KG richness — fair: Oracle gets full KG (upper bound);
        # ALL other methods share the same richness controlled by --partial-kg.
        # This removes Oracle-level information from D-only and ensures every
        # non-Oracle method starts from identical prior knowledge.
        if method == "Oracle":
            kg = env.get_full_kg()
        elif partial_kg:
            # 50% of task objects have known locations → mixed D/U routing
            kg = env.get_partial_kg(known_fraction=0.5)
        else:
            # Rooms + receptacles only; no task object locations pre-known
            kg = env.get_initial_kg()

        # Extract goal relations
        relations = _extract_goal_relations(task_dir, scene_id)
        if not relations:
            return RunResult(method=method, task=task, scene_id=scene_id,
                             completed=False, outer_steps=0, rooms_visited=0,
                             n_d_steps=0, n_u_steps=0, n_goals=0, elapsed_s=0.0,
                             error="no goal relations")

        # Build task graph with appropriate labeling strategy
        if method in ("Oracle", "KG-ADAPT", "No-LLM", "Heuristic"):
            # Adaptive D/U routing: D if child location known in KG, else U
            task_graph = _build_task_graph(relations, kg, force_label=None)
        elif method == "No-D":
            # All steps forced to U (POMDP search); ablates D/U routing distinction
            task_graph = _build_task_graph(relations, kg, force_label="U")
        elif method == "Tagger-ADAPT":
            # Full 3-layer tagger ablation: start all U, let LLM upgrade high-certainty steps
            task_graph = _build_task_graph(relations, kg, force_label=None)
            for step in task_graph.steps:
                step.tag.certainty = 0.0
        elif method == "Partial-PDDL":
            task_graph = _build_task_graph(relations, kg, force_label="D")
        elif method in ("D-only", "U-only", "Search-only", "POMDP-only"):
            task_graph = _build_task_graph(relations, kg, force_label="U")
        else:
            raise ValueError(f"Unknown method: {method}")

        # Choose LLM client per method
        # No-LLM: random room/anchor ranking → ablates LLM prior contribution
        # Oracle: full KG → all D-steps → no room search needed
        # Heuristic / No-D: LLM prior + heuristic or POMDP search
        if method in ("KG-ADAPT", "Heuristic", "No-D", "Tagger-ADAPT", "D-only", "POMDP-only"):
            agent_llm = llm_client
        else:
            agent_llm = None

        # D→U fallback: disabled for No-D and all pure-mode baselines
        allow_downgrade = method not in (
            "No-D", "Partial-PDDL", "D-only", "U-only", "Search-only", "POMDP-only"
        )

        # local_search_mode controls the anchor-level search algorithm:
        #   "heuristic" — Heuristic: greedy visit anchors in LLM-ranked order, no belief update
        #   "dynamic"   — KG-ADAPT / No-LLM / No-D: compile anchor-level MOMDP online + POMCP
        if method in ("Heuristic", "Search-only", "D-only"):
            local_search_mode = "heuristic"
        else:
            local_search_mode = "dynamic"

        agent = KGAdaptAgent(
            schema=_build_schema(),
            kg=kg,
            llm_client=agent_llm,
            llm_model=llm_model if agent_llm else "none",
            max_outer_steps=60,
            max_inner_steps=20,
            allow_d_to_u_downgrade=allow_downgrade,
            local_search_mode=local_search_mode,
        )

        # Wire 3-layer tagger BEFORE counting D/U steps so reported counts
        # reflect post-annotation routing decisions, not the initial heuristic.
        agent.annotate_task(task, task_graph)

        route_counts = agent.preview_routes(task_graph)
        n_d = route_counts["direct"]
        n_u = route_counts["search"]

        t0 = time.time()
        result = agent.run(task_graph, env)
        elapsed = round(time.time() - t0, 2)

        return RunResult(
            method=method,
            task=task,
            scene_id=scene_id,
            completed=result["completed"],
            outer_steps=result["outer_steps"],
            rooms_visited=env.n_rooms_visited,
            distance_m=round(env.get_total_distance(), 2) if hasattr(env, "get_total_distance") else 0.0,
            n_d_steps=n_d,
            n_u_steps=n_u,
            n_goals=len(relations),
            elapsed_s=elapsed,
            controller_steps=env.get_controller_steps() if hasattr(env, "get_controller_steps") else 0,
            llm_calls=result.get("llm_calls", 0),
            plan_time_s=result.get("plan_time_s", 0.0),
            failed_steps=result.get("failed_steps", []),
            error=result.get("error", ""),
        )

    except Exception as exc:
        logger.exception("run_method %s scene %d failed: %s", method, scene_id, exc)
        return RunResult(
            method=method, task=task, scene_id=scene_id,
            completed=False, outer_steps=0, rooms_visited=0,
            distance_m=0.0,
            n_d_steps=0, n_u_steps=0, n_goals=0, elapsed_s=0.0,
            error=str(exc),
        )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

METHODS = ["KG-ADAPT", "No-LLM", "Heuristic", "No-D"]
ABLATION_METHODS = ["KG-ADAPT", "No-LLM", "Heuristic", "No-D"]


# ---------------------------------------------------------------------------
# EPoG baseline runner (monkey-patches ChatGPT to use our llm_client)
# ---------------------------------------------------------------------------

def _make_patched_chatgpt_class(
    llm_client: Any,
    llm_model: str,
    counter_ref: Optional[Dict[str, int]] = None,
):
    """Return a ChatGPT-compatible class that routes calls through llm_client."""
    class PatchedChatGPT:
        def __init__(self):
            pass

        def get_response_text(self, system_message, user_message, schema):
            if counter_ref is not None:
                counter_ref["count"] = counter_ref.get("count", 0) + 1
            kwargs = dict(
                model=llm_model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message},
                ],
            )
            if schema is not None:
                kwargs["response_format"] = {"type": "json_schema", "json_schema": schema}
            resp = llm_client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content

    return PatchedChatGPT


def _patch_epog_camera_observations(
    env: Any,
    *,
    use_detic: bool = True,
    detic_score_thresh: float = 0.15,
) -> None:
    """Monkey-patch ProcEnv.get_observations() to use camera + optional Detic visibility.

    EPoG's default get_observations() is a symbolic all-knowing query: it returns
    every object in the current room that is not inside a closed container.
    This is unrealistic — a real robot cannot see all objects from a single position.

    This patch replaces the observation with camera-based visibility:
    1. Teleport to room centre (nearest reachable grid node).
    2. Do a 360° scan (4 rotations × 3 pitches) collecting visible objects.
       In Detic mode, object categories must be detected by Detic; AI2-THOR
       metadata is used only to map detected categories back to object ids.
    3. Filter node_visible to only camera-visible EPoG nodes.
    4. Rooms/receptacles (base nodes) are always visible (structural knowledge).

    The Observation dataclass structure is preserved so update_belief_graph() works.
    """
    import cv2 as _cv2
    import math as _math
    from epog.envs.proc_env import Observation as EPoGObservation
    from pog.graph.node import ContainmentState
    from pog.planning.action import ActionType
    from kg_adapt.env.ai2thor_env import (
        _BASIN_SURFACE_CATEGORIES,
        _LARGE_SURFACE_CATEGORIES,
        _OPENABLE_CATEGORIES,
        _SCAN_POSITION_EPS,
        _SCAN_VIEW_PROFILES,
        _SOFT_SURFACE_CATEGORIES,
        _VERTICAL_SURFACE_CATEGORIES,
    )

    detic = None
    if use_detic:
        from kg_adapt.perception.detic_detector import DeticDetector

        detic = DeticDetector(score_thresh=detic_score_thresh)
    physically_open_containers: set[int] = set()

    # Build AI2-THOR objectId → EPoG node_id map once
    def _build_ai2thor_map(sg):
        mapping = {}
        for nid, node in sg.node_dict.items():
            if node.is_virtual():
                continue
            si = node.semantic_info
            if not si:
                continue
            ai2thor_id = si.get("id") if isinstance(si, dict) else None
            if ai2thor_id:
                mapping[ai2thor_id] = nid
        return mapping

    def _collect_visible_from_event(event, visible_ai2thor_ids, detection_scores):
        if event is None:
            return
        metadata = getattr(event, "metadata", {}) or {}
        if not metadata.get("lastActionSuccess", True):
            return
        if use_detic and detic is not None:
            frame = getattr(event, "frame", None)
            if frame is None:
                return
            bgr = _cv2.cvtColor(frame, _cv2.COLOR_RGB2BGR)
            if bgr.shape[0] < 400:
                bgr = _cv2.resize(bgr, (600, 600), interpolation=_cv2.INTER_LINEAR)
            detected_cats = detic.detect_all(bgr)
            h, w = bgr.shape[:2]
            crop_y = int(h * 0.45)
            surface_crop = bgr[crop_y:, :]
            if surface_crop.size > 0:
                scale = max(1.0, 600.0 / float(min(surface_crop.shape[:2])))
                surface_up = _cv2.resize(
                    surface_crop,
                    (int(round(w * scale)), int(round((h - crop_y) * scale))),
                    interpolation=_cv2.INTER_LINEAR,
                )
                surface_cats = detic.detect_all(surface_up)
                for cat, score in surface_cats.items():
                    if score > detected_cats.get(cat, 0.0):
                        detected_cats[cat] = score
            for obj in metadata.get("objects", []):
                cat = obj.get("objectType", "")
                if cat in detected_cats:
                    aid = obj["objectId"]
                    visible_ai2thor_ids.add(aid)
                    score = float(detected_cats[cat])
                    if aid not in detection_scores or score > detection_scores[aid]:
                        detection_scores[aid] = score
        else:
            visible_ai2thor_ids.update(
                obj["objectId"]
                for obj in metadata.get("objects", [])
                if obj.get("visible")
            )

    def _anchor_scan_profile(category: str, *, opened_container: bool = False):
        if opened_container and category in {"Refrigerator", "Fridge"}:
            return dict(_SCAN_VIEW_PROFILES["container_large_open"])
        if opened_container or category in _OPENABLE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["container_open"])
        if category in _LARGE_SURFACE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["surface_large"])
        if category in _SOFT_SURFACE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["surface_soft"])
        if category in _VERTICAL_SURFACE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["surface_vertical"])
        if category in _BASIN_SURFACE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["surface_basin"])
        return dict(_SCAN_VIEW_PROFILES["surface_small"])

    def _target_xz(sg, node_id: int):
        node = sg.node_dict.get(node_id)
        if node is None:
            return None
        si = node.semantic_info or {}
        pos = si.get("position", {}) if isinstance(si, dict) else {}
        if not pos:
            return None
        return float(pos.get("x", 0.0)), float(pos.get("z", 0.0))

    def _node_yaw_degrees(sg, node_id: int) -> float:
        node = sg.node_dict.get(node_id)
        if node is None:
            return 0.0
        rotation = (node.semantic_info or {}).get("rotation", {})
        if isinstance(rotation, dict):
            return float(rotation.get("y", 0.0))
        return 0.0

    def _rotate_local_offset(dx: float, dz: float, yaw_deg: float):
        theta = _math.radians(yaw_deg)
        world_dx = dx * _math.cos(theta) + dz * _math.sin(theta)
        world_dz = -dx * _math.sin(theta) + dz * _math.cos(theta)
        return world_dx, world_dz

    def _anchor_scan_targets(sg, *, node_id: int, category: str, opened_container: bool = False):
        target_xz = _target_xz(sg, node_id)
        if target_xz is None:
            return []
        center_x, center_z = target_xz
        node = sg.node_dict.get(node_id)
        shape = getattr(node, "shape", None)
        size = getattr(shape, "size", None)
        if size is None or len(size) < 3:
            return [(center_x, center_z)]

        size_x = float(size[0])
        size_z = float(size[2])
        yaw_deg = _node_yaw_degrees(sg, node_id)

        local_offsets = [(0.0, 0.0)]
        if opened_container and category in {"Refrigerator", "Fridge"}:
            x_off = min(0.24 * size_x, 0.26)
            z_off = min(0.16 * size_z, 0.16)
            local_offsets.extend([(-x_off, z_off), (x_off, z_off)])
        elif category in _LARGE_SURFACE_CATEGORIES:
            axis_dx = min(0.22 * size_x, 0.38)
            axis_dz = min(0.22 * size_z, 0.28)
            local_offsets.extend([
                (-axis_dx, 0.0),
                (axis_dx, 0.0),
                (0.0, -axis_dz),
                (0.0, axis_dz),
            ])

        targets = []
        for local_dx, local_dz in local_offsets:
            world_dx, world_dz = _rotate_local_offset(local_dx, local_dz, yaw_deg)
            point = (center_x + world_dx, center_z + world_dz)
            if all(_math.dist(point, prev) > _SCAN_POSITION_EPS for prev in targets):
                targets.append(point)
        return targets

    def _reachable_points_near_target(nav_map, *, target_x: float, target_z: float, radius_max: float):
        candidates = []
        max_r2 = radius_max * radius_max
        for x, z in zip(nav_map.reachable_xs, nav_map.reachable_zs):
            dx = x - target_x
            dz = z - target_z
            if dx * dx + dz * dz <= max_r2:
                candidates.append((float(x), float(z)))
        return candidates

    def _select_anchor_viewpoints(nav_map, *, target_x: float, target_z: float, profile):
        candidates = _reachable_points_near_target(
            nav_map,
            target_x=target_x,
            target_z=target_z,
            radius_max=float(profile["radius_max"]),
        )
        if not candidates:
            nearest = nav_map.find_nearest_node(target_x, target_z)
            return [(float(nearest[0]), float(nearest[1]))]

        desired_radius = float(profile["radius"])
        selected = []
        for angle_deg in profile["view_angles"]:
            theta = _math.radians(float(angle_deg))
            desired = (
                target_x + desired_radius * _math.sin(theta),
                target_z + desired_radius * _math.cos(theta),
            )
            ranked = sorted(
                candidates,
                key=lambda p: (
                    (p[0] - desired[0]) ** 2 + (p[1] - desired[1]) ** 2,
                    (p[0] - target_x) ** 2 + (p[1] - target_z) ** 2,
                ),
            )
            for cand in ranked:
                if all(_math.dist(cand, prev) > _SCAN_POSITION_EPS for prev in selected):
                    selected.append(cand)
                    break

        if not selected:
            nearest = nav_map.find_nearest_node(target_x, target_z)
            return [(float(nearest[0]), float(nearest[1]))]
        return selected

    def _yaw_towards(*, source_x: float, source_z: float, target_x: float, target_z: float) -> float:
        return _math.degrees(_math.atan2(target_x - source_x, target_z - source_z)) % 360

    def _teleport_full(controller, *, nav_x: float, nav_z: float, yaw: float, horizon: float):
        prev_pos = controller.last_event.metadata["agent"]["position"]
        return controller.step(
            "TeleportFull",
            position={"x": nav_x, "y": prev_pos["y"], "z": nav_z},
            rotation={"x": 0.0, "y": yaw, "z": 0.0},
            horizon=horizon,
            standing=True,
        )

    def _collect_local_anchor_scan(
        controller,
        nav_map,
        *,
        target_x: float,
        target_z: float,
        profile,
        visible_ai2thor_ids,
        detection_scores,
    ):
        viewpoints = _select_anchor_viewpoints(
            nav_map,
            target_x=target_x,
            target_z=target_z,
            profile=profile,
        )
        for nav_x, nav_z in viewpoints:
            base_yaw = _yaw_towards(
                source_x=nav_x,
                source_z=nav_z,
                target_x=target_x,
                target_z=target_z,
            )
            for yaw_offset in profile["yaw_offsets"]:
                yaw = (base_yaw + float(yaw_offset)) % 360
                for horizon in profile["horizons"]:
                    event = _teleport_full(
                        controller,
                        nav_x=nav_x,
                        nav_z=nav_z,
                        yaw=yaw,
                        horizon=float(horizon),
                    )
                    if event.metadata.get("lastActionSuccess", False):
                        _collect_visible_from_event(
                            event, visible_ai2thor_ids, detection_scores
                        )

    def _sample_scan_positions(sg, nav_map, room_x: float, room_z: float, room_id: int | None = None):
        candidates = None
        if room_id is not None:
            xs, zs = [room_x], [room_z]
            for child_id, edge in sg.edge_dict.items():
                if edge.parent_id != room_id:
                    continue
                node = sg.node_dict.get(child_id)
                if node is None or node.is_virtual():
                    continue
                si = node.semantic_info or {}
                pos = si.get("position", {}) if isinstance(si, dict) else {}
                if pos:
                    xs.append(float(pos.get("x", room_x)))
                    zs.append(float(pos.get("z", room_z)))
            if len(xs) > 1:
                margin = 1.0
                x_min, x_max = min(xs) - margin, max(xs) + margin
                z_min, z_max = min(zs) - margin, max(zs) + margin
                candidates = [
                    (x, z)
                    for x, z in zip(nav_map.reachable_xs, nav_map.reachable_zs)
                    if x_min <= x <= x_max and z_min <= z <= z_max
                ]

        if not candidates:
            scan_radius = 4.0
            candidates = [
                (x, z)
                for x, z in zip(nav_map.reachable_xs, nav_map.reachable_zs)
                if (x - room_x) ** 2 + (z - room_z) ** 2 <= scan_radius ** 2
            ]

        if not candidates:
            return [nav_map.find_nearest_node(room_x, room_z)]

        seed = nav_map.find_nearest_node(room_x, room_z)
        selected = [seed]
        remaining = [p for p in candidates if p != seed]
        n_scan_positions = 16
        while len(selected) < n_scan_positions and remaining:
            best = max(
                remaining,
                key=lambda p: min(
                    (p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2
                    for s in selected
                ),
            )
            selected.append(best)
            remaining.remove(best)
        return selected

    def _sync_physical_container_state(sg, controller, nav_map, node_id: int, opened: bool) -> bool:
        node = sg.node_dict.get(node_id)
        if node is None or node.is_virtual() or node.category not in _OPENABLE_CATEGORIES:
            return False
        ai2thor_id = _build_ai2thor_map(sg).get(node_id)
        if ai2thor_id is None:
            return False
        action_name = "OpenObject" if opened else "CloseObject"
        target_xz = _target_xz(sg, node_id)
        profile = _anchor_scan_profile(node.category, opened_container=opened)

        if target_xz is None:
            event = controller.step(action_name, objectId=ai2thor_id, forceAction=True)
            success = bool(event.metadata.get("lastActionSuccess", False))
        else:
            target_x, target_z = target_xz
            success = False
            for nav_x, nav_z in _select_anchor_viewpoints(
                nav_map,
                target_x=target_x,
                target_z=target_z,
                profile=profile,
            ):
                base_yaw = _yaw_towards(
                    source_x=nav_x,
                    source_z=nav_z,
                    target_x=target_x,
                    target_z=target_z,
                )
                for yaw_offset in profile["yaw_offsets"]:
                    tp_event = _teleport_full(
                        controller,
                        nav_x=nav_x,
                        nav_z=nav_z,
                        yaw=(base_yaw + float(yaw_offset)) % 360,
                        horizon=0.0,
                    )
                    if not tp_event.metadata.get("lastActionSuccess", False):
                        continue
                    event = controller.step(action_name, objectId=ai2thor_id, forceAction=True)
                    success = bool(event.metadata.get("lastActionSuccess", False))
                    if success:
                        break
                if success:
                    break

        if success:
            if opened:
                physically_open_containers.add(node_id)
            else:
                physically_open_containers.discard(node_id)
        return success

    def _scan_room(sg, controller, nav_map, room_id: int):
        room_node = sg.node_dict[room_id]
        room_si = room_node.semantic_info or {}
        room_pos = room_si.get("position", {}) if isinstance(room_si, dict) else {}
        room_x = float(room_pos.get("x", 0.0))
        room_z = float(room_pos.get("z", 0.0))

        visible_ai2thor_ids = set()
        detection_scores = {}
        for nav_x, nav_z in _sample_scan_positions(sg, nav_map, room_x, room_z, room_id=room_id):
            tp_event = _teleport_full(
                controller,
                nav_x=float(nav_x),
                nav_z=float(nav_z),
                yaw=0.0,
                horizon=0.0,
            )
            if not tp_event.metadata.get("lastActionSuccess", False):
                continue
            for _ in range(4):
                _collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)
                _collect_visible_from_event(controller.step("LookUp", degrees=30), visible_ai2thor_ids, detection_scores)
                _collect_visible_from_event(controller.step("LookDown", degrees=60), visible_ai2thor_ids, detection_scores)
                controller.step("LookUp", degrees=30)
                controller.step("RotateRight", degrees=90)

        for child_id, edge in list(sg.edge_dict.items()):
            if edge.parent_id != room_id:
                continue
            container_node = sg.node_dict.get(child_id)
            if (
                container_node is None
                or container_node.is_virtual()
                or container_node.category not in _OPENABLE_CATEGORIES
            ):
                continue
            if not _sync_physical_container_state(sg, controller, nav_map, child_id, True):
                continue
            profile = _anchor_scan_profile(container_node.category, opened_container=True)
            for target_x, target_z in _anchor_scan_targets(
                sg,
                node_id=child_id,
                category=container_node.category,
                opened_container=True,
            ):
                _collect_local_anchor_scan(
                    controller,
                    nav_map,
                    target_x=target_x,
                    target_z=target_z,
                    profile=profile,
                    visible_ai2thor_ids=visible_ai2thor_ids,
                    detection_scores=detection_scores,
                )
            _sync_physical_container_state(sg, controller, nav_map, child_id, False)

        return visible_ai2thor_ids, detection_scores

    def _scan_anchor(sg, controller, nav_map, anchor_id: int):
        anchor_node = sg.node_dict.get(anchor_id)
        if anchor_node is None:
            return set(), {}
        opened_container = (
            anchor_node.category in _OPENABLE_CATEGORIES
            and anchor_node.state == ContainmentState.Opened
        )
        visible_ai2thor_ids = set()
        detection_scores = {}
        profile = _anchor_scan_profile(anchor_node.category, opened_container=opened_container)
        target_xz = _target_xz(sg, anchor_id)
        if target_xz is None:
            _collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)
            return visible_ai2thor_ids, detection_scores

        for target_x, target_z in _anchor_scan_targets(
            sg,
            node_id=anchor_id,
            category=anchor_node.category,
            opened_container=opened_container,
        ):
            _collect_local_anchor_scan(
                controller,
                nav_map,
                target_x=target_x,
                target_z=target_z,
                profile=profile,
                visible_ai2thor_ids=visible_ai2thor_ids,
                detection_scores=detection_scores,
            )
        return visible_ai2thor_ids, detection_scores

    def _observe_current_pose(controller):
        visible_ai2thor_ids = set()
        detection_scores = {}
        _collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)
        _collect_visible_from_event(controller.step("LookUp", degrees=20), visible_ai2thor_ids, detection_scores)
        _collect_visible_from_event(controller.step("LookDown", degrees=40), visible_ai2thor_ids, detection_scores)
        controller.step("LookUp", degrees=20)
        for _ in range(3):
            controller.step("RotateRight", degrees=90)
            _collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)
        return visible_ai2thor_ids, detection_scores

    # Base node ids (rooms + receptacles) — always structurally visible
    base_ids = set(env.state_graph.get_base_nodes_id())
    orig_step = env.step

    def _camera_get_observations():
        sg = env.state_graph
        controller = env.controller
        nav_map = env.nav_map
        current_anchor_id = sg.robot_node_id

        # --- Symbolic part: get room + all candidate nodes ---
        character_id = sg.robot_node_id
        cur_room_id = sg.get_parent_room_id(character_id)
        cur_room = sg.node_dict[cur_room_id]
        nodes_id = sg.get_subgraph(cur_room_id)
        current_anchor = sg.node_dict.get(current_anchor_id, cur_room)
        last_action = getattr(env, "_epog_last_action", None)
        if last_action is not None and last_action.action_type in {ActionType.Open, ActionType.Close}:
            target_id = last_action.del_edge[1]
            _sync_physical_container_state(
                sg,
                controller,
                nav_map,
                target_id,
                last_action.action_type == ActionType.Open,
            )
        elif (
            current_anchor is not None
            and current_anchor.category in _OPENABLE_CATEGORIES
            and current_anchor.state == ContainmentState.Opened
            and current_anchor_id not in physically_open_containers
        ):
            _sync_physical_container_state(sg, controller, nav_map, current_anchor_id, True)

        scan_mode = "current_pose"
        if current_anchor is None or current_anchor.is_room():
            visible_ai2thor_ids, detection_scores = _scan_room(sg, controller, nav_map, cur_room_id)
            scan_mode = "room"
        elif last_action is not None and last_action.action_type == ActionType.Walk:
            visible_ai2thor_ids, detection_scores = _scan_anchor(sg, controller, nav_map, current_anchor_id)
            scan_mode = "anchor"
        elif last_action is not None and last_action.action_type == ActionType.Open:
            visible_ai2thor_ids, detection_scores = _scan_anchor(sg, controller, nav_map, current_anchor_id)
            scan_mode = "anchor"
        else:
            visible_ai2thor_ids, detection_scores = _observe_current_pose(controller)

        ai2thor_map = _build_ai2thor_map(sg)
        visible_epog_ids = {ai2thor_map[aid] for aid in visible_ai2thor_ids if aid in ai2thor_map}

        # --- Build filtered node_visible ---
        node_visible = {cur_room_id: cur_room}
        closed_containers = set()
        for node_id in nodes_id:
            node = sg.node_dict[node_id]
            # Base nodes (rooms, receptacles) always visible
            if node_id in base_ids:
                if node.state == ContainmentState.Closed:
                    closed_containers.add(node_id)
                node_visible[node_id] = node
                continue
            # Task objects: only if camera-visible AND not in closed container
            parent_node = sg.get_parent_receptacle(node_id)
            if (parent_node.id != node_id
                    and parent_node.state == ContainmentState.Closed):
                continue
            if node_id in visible_epog_ids:
                node_visible[node_id] = node

        edge_visible = {}
        for edge in sg.edge_dict.values():
            if edge.child_id in node_visible and edge.parent_id in node_visible:
                edge_visible[edge.child_id] = edge

        # Match KG-ADAPT semantics: Detic only determines visibility. If a
        # visible object lacks an explicit parent edge in the filtered graph,
        # keep it edge-less instead of forcing it onto the current anchor.

        obs = EPoGObservation(cur_room, node_visible, edge_visible, list(closed_containers))
        # Carry the actual scan support so EPoG can distinguish
        # "the current anchor was searched" from "the whole room was searched".
        if (
            current_anchor is not None
            and not current_anchor.is_room()
            and current_anchor_id not in closed_containers
            and scan_mode == "anchor"
        ):
            obs.observed_receptacle_ids = [current_anchor_id]
        else:
            obs.observed_receptacle_ids = []
        return obs

    def _patched_step(action):
        env._epog_last_action = action
        return orig_step(action)

    env.step = _patched_step
    env.get_observations = _camera_get_observations


def run_epog_baseline(task_dir: str, scene_id: int,
                      method: str = "EPoG-LLM",
                      llm_client: Optional[Any] = None,
                      llm_model: str = "gpt-5",
                      use_detic: bool = True,
                      detic_score_thresh: float = 0.15,
                      max_action_budget: Optional[int] = 4,
                      max_controller_steps: Optional[int] = None) -> RunResult:
    """Run EPoG's own main_loop() as an external baseline.

    method="EPoG-LLM":    global_agent='llm', monkey-patches ChatGPT.
    method="EPoG-Expert": global_agent='expert', no LLM needed.
    local_agent is always 'expert' (rule-based replanner).
    """
    import epog.utils.gpt_helper as _gpt_mod
    from epog.algorithm.epog.EPoG import EPoG
    from epog.envs.proc_env import ProcEnv
    from kg_adapt.env.ai2thor_env import _install_controller_step_budget

    task = os.path.basename(task_dir)
    orig_chatgpt = _gpt_mod.ChatGPT
    use_llm = (method == "EPoG-LLM") and (llm_client is not None)
    llm_counter = {"count": 0}

    try:
        # For EPoG-Expert: patch ChatGPT.__init__ to no-op so Planner() doesn't
        # raise on missing OPENAI_API_KEY (expert mode never calls LLM methods).
        if not use_llm:
            import epog.utils.gpt_helper as _gpt_mod2
            _orig_init = _gpt_mod2.ChatGPT.__init__
            _gpt_mod2.ChatGPT.__init__ = lambda self: None

        # Monkey-patch ChatGPT only for EPoG-LLM
        if use_llm:
            patched = _make_patched_chatgpt_class(llm_client, llm_model, llm_counter)
            _gpt_mod.ChatGPT = patched
            import epog.algorithm.llm_prompt.object_room_location as _orl
            import epog.algorithm.llm_prompt.object_receptacle_location as _orecp
            import epog.algorithm.epog.planner_dynamic as _planner_mod
            _orl.ChatGPT = patched
            _orecp.ChatGPT = patched
            _planner_mod.ChatGPT = patched

            # Also patch the two high-level functions directly to avoid pydantic schema issues
            def _patched_get_most_likely_room(object_category, room_list):
                llm_counter["count"] += 1
                resp = llm_client.chat.completions.create(
                    model=llm_model,
                    messages=[
                        {"role": "system", "content": "You are a household robot. Reply with ONLY the room name, nothing else."},
                        {"role": "user", "content": f"Which room is most likely to contain a {object_category}? Options: {room_list}. Reply with only the room name."},
                    ],
                )
                answer = resp.choices[0].message.content.strip().strip('"').strip("'")
                # Match to closest option
                for r in room_list:
                    if r.lower() in answer.lower() or answer.lower() in r.lower():
                        return r
                return room_list[0]

            def _patched_get_most_likely_receptacle(object_category, room, receptcle):
                llm_counter["count"] += 1
                resp = llm_client.chat.completions.create(
                    model=llm_model,
                    messages=[
                        {"role": "system", "content": "You are a household robot. Reply with ONLY the receptacle name, nothing else."},
                        {"role": "user", "content": f"In a {room}, which receptacle most likely contains a {object_category}? Options: {receptcle}. Reply with only the receptacle name."},
                    ],
                )
                answer = resp.choices[0].message.content.strip().strip('"').strip("'")
                for r in receptcle:
                    if r.lower() in answer.lower() or answer.lower() in r.lower():
                        return r
                return receptcle[0]

            _orl.get_most_likely_room = _patched_get_most_likely_room
            _orecp.get_most_likely_receptacle = _patched_get_most_likely_receptacle
            import epog.algorithm.llm_prompt as _llm_prompt_pkg
            _llm_prompt_pkg.get_most_likely_room = _patched_get_most_likely_room
            _llm_prompt_pkg.get_most_likely_receptacle = _patched_get_most_likely_receptacle
            _planner_mod.get_most_likely_room = _patched_get_most_likely_room
            _planner_mod.get_most_likely_receptacle = _patched_get_most_likely_receptacle

        env = ProcEnv(task_dir, scene_id)
        try:
            controller_counter = _install_controller_step_budget(
                env.controller,
                max_controller_steps,
            )
            _patch_epog_camera_observations(
                env,
                use_detic=use_detic,
                detic_score_thresh=detic_score_thresh,
            )
            epog = EPoG(env, global_agent="llm" if use_llm else "expert",
                        local_agent="expert", path_opt=False)
            budget_exhausted = False
            orig_roll_out = epog.roll_out
            n_roll_outs = 0

            def _budgeted_roll_out(action):
                nonlocal budget_exhausted, n_roll_outs
                if max_action_budget is not None and n_roll_outs >= max_action_budget:
                    budget_exhausted = True
                    raise RuntimeError("budget_exhausted")
                n_roll_outs += 1
                return orig_roll_out(action)

            epog.roll_out = _budgeted_roll_out

            t0 = time.time()
            try:
                epog.main_loop()
            except RuntimeError as exc:
                if str(exc) != "budget_exhausted":
                    raise
            elapsed = round(time.time() - t0, 2)

            metrics = epog.eval()
            rooms_visited = sum(1 for v in epog.room_visited.values() if v)
        finally:
            env.close()

        return RunResult(
            method=method,
            task=task,
            scene_id=scene_id,
            completed=(metrics.success and not budget_exhausted),
            outer_steps=metrics.action_seq_len,
            rooms_visited=rooms_visited,
            distance_m=round(metrics.moving_cost, 2),
            n_d_steps=0,
            n_u_steps=0,
            n_goals=0,
            elapsed_s=elapsed,
            controller_steps=controller_counter.get("count", 0),
            llm_calls=llm_counter.get("count", 0),
            error="" if not budget_exhausted else "budget_exhausted",
        )

    except Exception as exc:
        logger.exception("run_epog_baseline scene %d failed: %s", scene_id, exc)
        return RunResult(
            method=method, task=task, scene_id=scene_id,
            completed=False, outer_steps=0, rooms_visited=0,
            distance_m=0.0, n_d_steps=0, n_u_steps=0, n_goals=0,
            elapsed_s=0.0, llm_calls=llm_counter.get("count", 0), error=str(exc),
        )
    finally:
        _gpt_mod.ChatGPT = orig_chatgpt
        # Restore ChatGPT.__init__ if it was patched for expert mode
        if not use_llm:
            try:
                import epog.utils.gpt_helper as _gpt_mod2
                _gpt_mod2.ChatGPT.__init__ = _orig_init
            except Exception:
                pass
        try:
            import epog.algorithm.llm_prompt.object_room_location as _orl
            import epog.algorithm.llm_prompt.object_receptacle_location as _orecp
            import epog.algorithm.epog.planner_dynamic as _planner_mod
            import epog.algorithm.llm_prompt as _llm_prompt_pkg
            from epog.algorithm.llm_prompt.object_room_location import get_most_likely_room as _orig_room
            from epog.algorithm.llm_prompt.object_receptacle_location import get_most_likely_receptacle as _orig_recep
            _orl.ChatGPT = orig_chatgpt
            _orecp.ChatGPT = orig_chatgpt
            _planner_mod.ChatGPT = orig_chatgpt
            _orl.get_most_likely_room = _orig_room
            _orecp.get_most_likely_receptacle = _orig_recep
            _llm_prompt_pkg.get_most_likely_room = _orig_room
            _llm_prompt_pkg.get_most_likely_receptacle = _orig_recep
            _planner_mod.get_most_likely_room = _orig_room
            _planner_mod.get_most_likely_receptacle = _orig_recep
        except Exception:
            pass


def _print_per_scene_table(results: List[RunResult], task: str, scene_ids: List[int]) -> None:
    """Print a table showing all methods × all scenes."""
    print(f"\n{'='*80}")
    print(f"  Task: {task}  |  Scenes: {scene_ids}")
    print(f"{'='*80}")
    print(f"{'Method':<16} {'Scene':>6}  {'Done':>5}  {'Goals':>6}  "
          f"{'D/U':>5}  {'OuterSteps':>11}  {'RoomsVisited':>13}  {'Dist(m)':>8}  {'Time(s)':>8}")
    print("-" * 90)

    _all_methods = METHODS + [m for m in ABLATION_METHODS if m not in METHODS]
    active = [m for m in _all_methods if any(r.method == m for r in results)]
    by_method: Dict[str, List[RunResult]] = {m: [] for m in active}
    for r in results:
        by_method[r.method].append(r)

    for method in active:
        mrs = sorted(by_method[method], key=lambda r: r.scene_id)
        for r in mrs:
            du = f"{r.n_d_steps}/{r.n_u_steps}"
            done = "✓" if r.completed else "✗"
            err = f"  [{r.error[:30]}]" if r.error else ""
            print(f"{method:<16} {r.scene_id:>6}  {done:>5}  {r.n_goals:>6}  "
                  f"{du:>5}  {r.outer_steps:>11}  {r.rooms_visited:>13}  {r.distance_m:>8.1f}  {r.elapsed_s:>8}{err}")
        if by_method[method]:
            print()


def _print_summary_table(results: List[RunResult]) -> None:
    """Print per-method averages across all scenes."""
    from collections import defaultdict
    stats: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        stats[r.method]["completed"].append(float(r.completed))
        stats[r.method]["outer_steps"].append(r.outer_steps)
        stats[r.method]["rooms_visited"].append(r.rooms_visited)
        stats[r.method]["distance_m"].append(r.distance_m)
        stats[r.method]["elapsed_s"].append(r.elapsed_s)
        stats[r.method]["llm_calls"].append(r.llm_calls)
        stats[r.method]["plan_time_s"].append(r.plan_time_s)

    print(f"\n{'='*100}")
    print("  Aggregated over all scenes")
    print(f"{'='*100}")
    print(f"{'Method':<16}  {'SR%':>5}  {'AvgSteps':>9}  {'AvgRooms':>9}  {'AvgDist(m)':>11}  {'AvgTime(s)':>11}  {'LLMCalls':>9}  {'PlanTime(s)':>12}")
    print("-" * 100)
    _all_methods = METHODS + [m for m in ABLATION_METHODS if m not in METHODS]
    active = [m for m in _all_methods if m in stats]
    for method in active:
        s = stats.get(method, {})
        if not s:
            continue
        sr = sum(s["completed"]) / len(s["completed"]) * 100
        steps = sum(s["outer_steps"]) / len(s["outer_steps"])
        rooms = sum(s["rooms_visited"]) / len(s["rooms_visited"])
        avg_dist = sum(s["distance_m"]) / len(s["distance_m"])
        t = sum(s["elapsed_s"]) / len(s["elapsed_s"])
        llm = sum(s["llm_calls"]) / len(s["llm_calls"])
        pt = sum(s["plan_time_s"]) / len(s["plan_time_s"])
        print(f"{method:<16}  {sr:>4.0f}%  {steps:>9.1f}  {rooms:>9.1f}  {avg_dist:>11.1f}  {t:>11.2f}  {llm:>9.1f}  {pt:>12.3f}")
    print("=" * 100)

    # Delta vs No-LLM baseline (ablation context only)
    if "KG-ADAPT" in stats and "No-LLM" in stats:
        dist_saved = sum(stats["No-LLM"]["distance_m"]) - sum(stats["KG-ADAPT"]["distance_m"])
        llm_overhead = (
            sum(stats["KG-ADAPT"]["llm_calls"]) / len(stats["KG-ADAPT"]["llm_calls"])
            - sum(stats["No-LLM"]["llm_calls"]) / len(stats["No-LLM"]["llm_calls"])
        )
        print(f"\n  KG-ADAPT vs No-LLM: total dist saved = {dist_saved:+.1f}m, "
              f"extra LLM calls = {llm_overhead:+.1f}")


def _print_bootstrap_ci(results: List[RunResult], n_boot: int = 2000, alpha: float = 0.05) -> None:
    """Print 95% bootstrap confidence intervals for SR% and AvgRooms per method."""
    import random
    from collections import defaultdict

    stats: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        stats[r.method]["sr"].append(float(r.completed))
        stats[r.method]["rooms"].append(r.rooms_visited)

    print(f"\n{'='*80}")
    print("  95% Bootstrap Confidence Intervals (n_boot={})".format(n_boot))
    print(f"{'='*80}")
    print(f"{'Method':<16}  {'SR% (mean)':>12}  {'SR% 95% CI':>18}  {'Rooms (mean)':>13}  {'Rooms 95% CI':>18}")
    print("-" * 80)

    _all_methods = METHODS + [m for m in ABLATION_METHODS if m not in METHODS]
    active = [m for m in _all_methods if m in stats]
    for method in active:
        sr_vals = stats[method]["sr"]
        room_vals = stats[method]["rooms"]
        n = len(sr_vals)

        # Bootstrap
        sr_boots, room_boots = [], []
        for _ in range(n_boot):
            idx = [random.randint(0, n - 1) for _ in range(n)]
            sr_boots.append(sum(sr_vals[i] for i in idx) / n * 100)
            room_boots.append(sum(room_vals[i] for i in idx) / n)

        sr_boots.sort()
        room_boots.sort()
        lo, hi = int(n_boot * alpha / 2), int(n_boot * (1 - alpha / 2))
        sr_mean = sum(sr_vals) / n * 100
        room_mean = sum(room_vals) / n

        print(f"{method:<16}  {sr_mean:>11.1f}%  "
              f"[{sr_boots[lo]:>6.1f}%, {sr_boots[hi]:>6.1f}%]  "
              f"{room_mean:>12.2f}  "
              f"[{room_boots[lo]:>6.2f}, {room_boots[hi]:>6.2f}]")
    print("=" * 80)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Long-horizon comparison: KG-ADAPT vs baselines on EPoG scenes"
    )
    parser.add_argument("--task", default="prepare_breakfast")
    parser.add_argument("--scenes", default="4,69,134",
                        help="Comma-separated scene IDs (default: 4,69,134)")
    parser.add_argument("--data-dir", default="data/task")
    parser.add_argument("--real-llm", action="store_true",
                        help="Use real DeepSeek API (DEEPSEEK_API_KEY env var required)")
    parser.add_argument("--seeds", default="1",
                        help="Comma-separated random seeds for stochastic planning (default: 1)")
    parser.add_argument("--ci", action="store_true",
                        help="Compute 95%% bootstrap confidence intervals (requires n_seeds >= 3)")
    parser.add_argument("--methods", default="",
                        help="Comma-separated methods to run (overrides --ablation)")
    parser.add_argument("--ablation", action="store_true",
                        help="Run ablation methods (KG-ADAPT, No-LLM) instead of main table")
    parser.add_argument("--partial-kg", action="store_true",
                        help="Use partial KG (50%% known) for KG-ADAPT/No-LLM to produce mixed D/U routing")
    parser.add_argument("--use-detic", action="store_true",
                        help="Use Detic visual model instead of oracle metadata visibility")
    parser.add_argument("--detic-score-thresh", type=float, default=0.15,
                        help="Detic detection score threshold (default: 0.15)")
    args = parser.parse_args()

    scene_ids = [int(s.strip()) for s in args.scenes.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    if args.methods:
        methods = [m.strip() for m in args.methods.split(",")]
    elif args.ablation:
        methods = list(ABLATION_METHODS)
    else:
        methods = list(METHODS)
    task_dir = os.path.join(args.data_dir, args.task)

    if not os.path.isdir(task_dir):
        print(f"ERROR: task directory not found: {task_dir}", file=sys.stderr)
        print("Generate data first:", file=sys.stderr)
        print(f"  cd epog-main && DISPLAY=:0 PYTHONPATH=../src:. "
              f"../.venv/bin/python -c \"from epog.data_gen.task_proc_scene import ProcTask; "
              f"ProcTask().gen_task_by_name('{args.task}', num_scene=5, "
              f"save_path='../data/task')\"", file=sys.stderr)
        sys.exit(1)

    # Build LLM client
    llm_model = "gpt-5"
    if args.real_llm:
        from openai import OpenAI
        base_url = os.environ.get("OPENAI_BASE_URL", "https://toapis.com/v1")
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: set DEEPSEEK_API_KEY or OPENAI_API_KEY env var for --real-llm", file=sys.stderr)
            sys.exit(1)
        llm_client = OpenAI(api_key=api_key, base_url=base_url)
        llm_model = "gpt-5"
        llm_label = f"Real LLM ({base_url})"
    else:
        llm_client = _make_semantic_mock_llm()
        llm_label = "Mock semantic LLM"

    print(f"\nLong-horizon comparison")
    print(f"  Task:    {args.task}")
    print(f"  Scenes:  {scene_ids}")
    print(f"  Methods: {methods}")
    print(f"  Seeds:   {seeds}")
    print(f"  LLM:     {llm_label}")
    print()

    all_results: List[RunResult] = []
    import random as _random
    try:
        import numpy as _np
        _has_np = True
    except ImportError:
        _has_np = False

    # Stable method→int mapping (alphabetical order, process-independent)
    _method_idx = {m: i for i, m in enumerate(sorted(set(methods)))}

    for seed in seeds:
        for scene_id in scene_ids:
            for method in methods:
                # Reset RNG per (seed, scene, method) — stable across Python processes
                _rng_seed = seed * 100003 + scene_id * 997 + _method_idx[method] * 31
                _random.seed(_rng_seed)
                if _has_np:
                    try:
                        _np.random.seed(_rng_seed)
                    except Exception:
                        pass
                print(f"  [seed={seed}] {method:16s} scene {scene_id} ... ", end="", flush=True)
                if method in ("EPoG-LLM", "EPoG-Expert"):
                    # Fair budget: use MAX_CONTROLLER_STEPS (same primitive unit as KG-ADAPT).
                    # max_action_budget is disabled (None) so EPoG is not double-constrained
                    # by an architecture-specific high-level action count.
                    # Set MAX_CONTROLLER_STEPS env var to KG-ADAPT's measured controller_steps
                    # (recommend: max over all KG-ADAPT runs for the same task/scenes).
                    _ctrl_budget = int(os.environ["MAX_CONTROLLER_STEPS"]) \
                        if "MAX_CONTROLLER_STEPS" in os.environ else None
                    r = run_epog_baseline(task_dir, scene_id, method=method,
                                          llm_client=llm_client, llm_model=llm_model,
                                          max_action_budget=None,
                                          max_controller_steps=_ctrl_budget)
                else:
                    _ctrl_budget = int(os.environ["MAX_CONTROLLER_STEPS"]) \
                        if "MAX_CONTROLLER_STEPS" in os.environ else None
                    r = run_method(task_dir, scene_id, method, llm_client=llm_client,
                                   llm_model=llm_model,
                                   partial_kg=getattr(args, "partial_kg", False),
                                   use_detic=getattr(args, "use_detic", False),
                                   detic_score_thresh=getattr(args, "detic_score_thresh", 0.15),
                                   max_controller_steps=_ctrl_budget)
                r._seed = seed  # attach true seed for artifact
                status = "✓" if r.completed else f"✗ {r.error[:40]}" if r.error else "✗"
                print(f"{status}  rooms={r.rooms_visited}  steps={r.outer_steps}  "
                      f"d={r.n_d_steps}/u={r.n_u_steps}  time={r.elapsed_s}s")
                all_results.append(r)

    _print_per_scene_table(all_results, args.task, scene_ids)
    _print_summary_table(all_results)

    if args.ci and len(seeds) >= 3:
        _print_bootstrap_ci(all_results)

    # Archive raw results as JSON artifact
    import datetime
    os.makedirs("temp", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    artifact_path = f"temp/results_{args.task}_{ts}.json"
    artifact = {
        "task": args.task,
        "scenes": scene_ids,
        "seeds": seeds,
        "methods": methods,
        "llm": llm_label,
        "timestamp": ts,
        "results": [
            {
                "method": r.method, "task": r.task, "scene_id": r.scene_id,
                "seed": getattr(r, "_seed", 1),
                "completed": r.completed, "outer_steps": r.outer_steps,
                "rooms_visited": r.rooms_visited, "distance_m": r.distance_m,
                "n_d_steps": r.n_d_steps, "n_u_steps": r.n_u_steps,
                "n_goals": r.n_goals, "elapsed_s": r.elapsed_s,
                "llm_calls": r.llm_calls, "failed_steps": r.failed_steps,
                "error": r.error,
            }
            for r in all_results
        ],
    }
    with open(artifact_path, "w") as f:
        json.dump(artifact, f, indent=2)
    print(f"\n  Raw results saved → {artifact_path}")


if __name__ == "__main__":
    main()
