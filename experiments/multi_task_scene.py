"""Within-scene persistent KG memory experiment.

Demonstrates KG-ADAPT's within-scene memory: a shared KnowledgeGraph
accumulates object-location knowledge across task runs in the same scene,
turning expensive search steps into fast direct steps in later runs.

Five-method ablation design (aligned with long_horizon_comparison.py):
  KG-ADAPT  — persistent KG across tasks (ours)
  New-KG    — fresh KG before each task [ablates KG persistence]
  No-LLM-prior — persistent KG, no LLM room/anchor ranking [ablates LLM prior]
  No-DU     — persistent KG, no D/U routing (all U) [ablates routing distinction]
  No-decay  — persistent KG, no temporal staleness decay (λ=1)

Experiments
-----------
A. Same-task repeat (scene reset, KG kept):
   Run 1: fresh KG → U-steps, search rooms → complete
   Reset scene to initial state (reload ProcEnv), keep enriched KG
   Run 2: enriched KG from Run 1 → D-steps, 0 rooms searched → faster

B. Cross-task in same scene (no reset between tasks):
   Task 1 (prepare_breakfast): build KG while searching rooms
   Task 2 (movie_and_snack_night): shared objects (Bread, Plate) already
     in KG → those steps become D-steps; only new objects need U-step

C. Cross-task persistence (main benchmark):
   KG-ADAPT: persistent KG across tasks → rooms_visited monotonically non-increasing
   New-KG:   fresh KG each task → same rooms_visited every task (no learning)

Usage:
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/multi_task_scene.py [--real-llm]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional, Set

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers (shared with run_epog_scenes.py)
# ---------------------------------------------------------------------------

DEFAULT_EXCLUDE_OBJECT_CATEGORIES = {"Potato", "Watch"}


def _extract_goal_relations(
    task_dir: str,
    scene_id: int,
    exclude_object_categories: Optional[Set[str]] = None,
) -> List[Dict[str, str]]:
    from epog.envs.graph import SceneGraph
    scene_sub = os.path.join(task_dir, f"scene_{scene_id}")
    scene_json = os.path.join(scene_sub, f"{scene_id}_scene.json")
    with open(scene_json) as f:
        scene = json.load(f)
    start_json = os.path.join(scene_sub, f"{scene_id}_start.json")
    goal_json = os.path.join(scene_sub, f"{scene_id}_goal.json")
    with open(start_json) as f:
        start_raw = json.load(f)
    with open(goal_json) as f:
        goal_raw = json.load(f)
    start_g = SceneGraph("start", scene, scene_sub, file_name=f"{scene_id}_start.json")
    goal_g  = SceneGraph("goal",  scene, scene_sub, file_name=f"{scene_id}_goal.json")
    category_by_id: Dict[int, str] = {}
    for payload in start_raw.get("nodes", []) + goal_raw.get("nodes", []):
        try:
            node_id = int(payload.get("id"))
        except Exception:
            continue
        semantic_info = payload.get("semantic_info", {})
        category = str(semantic_info.get("category", ""))
        if category:
            category_by_id[node_id] = category

    excluded = {item.lower() for item in (exclude_object_categories or set())}
    relations = []
    for child_id, goal_edge in goal_g.edge_dict.items():
        if child_id in start_g.edge_dict:
            if start_g.edge_dict[child_id].parent_id != goal_edge.parent_id:
                child_category = category_by_id.get(int(child_id), "")
                if child_category.lower() in excluded:
                    continue
                relations.append(
                    {
                        "child_id": str(child_id),
                        "relation": str(goal_edge.relation_type),
                        "parent_id": str(goal_edge.parent_id),
                        "child_category": child_category,
                    }
                )
    return relations


def _build_task_graph(relations: List[Dict[str, str]], kg: Any, theta: float = 0.8) -> Any:
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag
    steps = []
    for i, relation in enumerate(relations):
        child_id = str(relation["child_id"])
        parent_id = str(relation["parent_id"])
        rel_type = str(relation["relation"])
        child_known = bool(kg.get_edges(child_id)) if kg is not None else False
        certainty = 1.0 if child_known else 0.0
        tag  = PredicateTag(name=rel_type, certainty=certainty, theta=theta)
        step = TaskStep(
            id=f"step_{i}_{rel_type}_{child_id}_to_{parent_id}",
            goal_conditions=[f"{rel_type}({child_id},{parent_id})"],
            tag=tag,
            route_policy="auto",
        )
        steps.append(step)
    return TaskGraph(steps=steps)


def _build_schema():
    from kg_adapt.tagger.human_schema import HumanSchema
    return HumanSchema(deterministic_candidates=["on", "in", "near"],
                       always_uncertain=[], ontology={})


def _run_one_task(task_dir: str, scene_id: int, kg: Any,
                  env=None, label: str = "",
                  kg_save_dir: Optional[str] = None,
                  llm_client: Optional[Any] = None,
                  llm_model: str = "gpt-5",
                  use_detic: bool = False,
                  detic_score_thresh: float = 0.15,
                  distance_cost_scale: float = 1.0,
                  max_search_distance_m: Optional[float] = None) -> Dict[str, Any]:
    """Run a single task. Creates/reuses env, returns metrics + env + kg.

    kg=None, env=None  → fresh env + fresh KG  (first run)
    kg=kg,   env=env   → reuse env + reuse KG  (KG-ADAPT: persistent KG)
    kg=None, env=env   → reuse env + fresh KG  (No-KG baseline: reset KG each run)

    kg_save_dir: if set, saves KG snapshot to {kg_save_dir}/{label}_kg.json
    """
    from kg_adapt.agent import KGAdaptAgent
    from kg_adapt.env.ai2thor_env import AI2THOREnv

    if env is None:
        env = AI2THOREnv(
            file_dir=task_dir,
            scene_id=scene_id,
            use_detic=use_detic,
            detic_score_thresh=detic_score_thresh,
        )
        env.reset()
        if kg is None:
            kg = env.get_initial_kg()
    else:
        # Reload the scene (reset to initial state)
        env.file_dir = task_dir
        env.reset()
        if kg is None:
            # No-KG baseline: rebuild fresh KG from scene structure
            kg = env.get_initial_kg()

    env.n_rooms_visited = 0  # reset per-task counter

    relations = _extract_goal_relations(task_dir, scene_id)
    task_graph = _build_task_graph(relations, kg)

    agent = KGAdaptAgent(
        schema=_build_schema(),
        kg=kg,
        llm_client=llm_client,
        llm_model=llm_model if llm_client else "none",
        max_outer_steps=60,
        max_inner_steps=20,
        max_search_distance_m=max_search_distance_m,
        distance_cost_scale=distance_cost_scale,
    )
    if llm_client is not None:
        agent.annotate_task(os.path.basename(task_dir), task_graph)
    route_counts = agent.preview_routes(task_graph)
    n_d = route_counts["direct"]
    n_u = route_counts["search"]

    t0 = time.time()
    result = agent.run(task_graph, env)
    elapsed = round(time.time() - t0, 2)

    metrics = {
        "label":         label,
        "task_dir":      os.path.basename(task_dir),
        "scene_id":      scene_id,
        "completed":     result["completed"],
        "outer_steps":   result["outer_steps"],
        "n_d":           n_d,
        "n_u":           n_u,
        "rooms_visited": env.n_rooms_visited,
        "kg_nodes":      len(kg._nodes),
        "kg_edges":      len(kg._edges),
        "elapsed_s":     elapsed,
    }

    # Save KG snapshot
    if kg_save_dir is not None:
        os.makedirs(kg_save_dir, exist_ok=True)
        safe_label = label.replace(" ", "_").replace("/", "-").replace(":", "")
        kg_path = os.path.join(kg_save_dir, f"{safe_label}_kg.json")
        kg.save(kg_path)
        metrics["kg_snapshot"] = kg_path
        logger.info("KG snapshot saved → %s (%d nodes, %d edges)",
                    kg_path, len(kg._nodes), len(kg._edges))

    logger.info("%s → %s", label, metrics)
    return metrics, env, kg


# ---------------------------------------------------------------------------
# Experiment A: same task repeated (reset scene, keep KG)
# ---------------------------------------------------------------------------

def experiment_a(task: str, scene_id: int, data_dir: str = "data/task",
                 kg_save_dir: str = "data/kg_snapshots",
                 llm_client: Optional[Any] = None,
                 llm_model: str = "gpt-5",
                 use_detic: bool = False,
                 detic_score_thresh: float = 0.15,
                 distance_cost_scale: float = 1.0,
                 max_search_distance_m: Optional[float] = None) -> List[Dict]:
    """Run same task twice under two conditions:

    KG-ADAPT: KG persists across runs → Run 2 should have more D-steps, fewer rooms visited.
    New-KG:   KG reset each run      → Run 2 identical to Run 1 (no learning).
    """
    task_dir = os.path.join(data_dir, task)

    # ── KG-ADAPT: keep KG between runs ──────────────────────────────────────
    logger.info("=== Experiment A [KG-ADAPT]: %s scene %d (×2, keep KG) ===",
                task, scene_id)
    m1, env, kg = _run_one_task(task_dir, scene_id, kg=None,
                                label="KG-ADAPT_Run1",
                                kg_save_dir=kg_save_dir,
                                llm_client=llm_client,
                                llm_model=llm_model,
                                use_detic=use_detic,
                                detic_score_thresh=detic_score_thresh,
                                distance_cost_scale=distance_cost_scale,
                                max_search_distance_m=max_search_distance_m)
    m2, env, kg = _run_one_task(task_dir, scene_id, kg=kg, env=env,
                                label="KG-ADAPT_Run2",
                                kg_save_dir=kg_save_dir,
                                llm_client=llm_client,
                                llm_model=llm_model,
                                use_detic=use_detic,
                                detic_score_thresh=detic_score_thresh,
                                distance_cost_scale=distance_cost_scale,
                                max_search_distance_m=max_search_distance_m)
    env.close()

    # ── New-KG baseline: reset KG each run ──────────────────────────────────
    logger.info("=== Experiment A [New-KG]: %s scene %d (×2, reset KG) ===",
                task, scene_id)
    m3, env2, _ = _run_one_task(task_dir, scene_id, kg=None,
                                label="New-KG_Run1",
                                kg_save_dir=kg_save_dir,
                                llm_client=llm_client,
                                llm_model=llm_model,
                                use_detic=use_detic,
                                detic_score_thresh=detic_score_thresh,
                                distance_cost_scale=distance_cost_scale,
                                max_search_distance_m=max_search_distance_m)
    m4, env2, _ = _run_one_task(task_dir, scene_id, kg=None, env=env2,
                                label="New-KG_Run2",
                                kg_save_dir=kg_save_dir,
                                llm_client=llm_client,
                                llm_model=llm_model,
                                use_detic=use_detic,
                                detic_score_thresh=detic_score_thresh,
                                distance_cost_scale=distance_cost_scale,
                                max_search_distance_m=max_search_distance_m)
    env2.close()

    # Restore display labels for table
    m1["label"] = "KG-ADAPT  Run 1 (fresh KG)"
    m2["label"] = "KG-ADAPT  Run 2 (enriched KG)"
    m3["label"] = "New-KG    Run 1 (fresh KG)"
    m4["label"] = "New-KG    Run 2 (reset KG)"
    return [m1, m2, m3, m4]


# ---------------------------------------------------------------------------
# Experiment B: cross-task in same scene (no reset between tasks)
# ---------------------------------------------------------------------------

def experiment_b(task_sequence: List[str], scene_id: int,
                 data_dir: str = "data/task",
                 reset_kg: bool = False,
                 llm_client: Optional[Any] = None,
                 llm_model: str = "gpt-5",
                 use_detic: bool = False,
                 detic_score_thresh: float = 0.15,
                 distance_cost_scale: float = 1.0,
                 max_search_distance_m: Optional[float] = None) -> List[Dict]:
    """Run different tasks in same scene with shared persistent KG.

    reset_kg=False (default): KG persists across tasks (KG-ADAPT).
    reset_kg=True:            KG reset before each task (No-KG baseline).
    """
    logger.info("=== Experiment B: scene %d tasks=%s reset_kg=%s ===",
                scene_id, task_sequence, reset_kg)

    from kg_adapt.env.ai2thor_env import AI2THOREnv

    kg = None
    env = None
    results = []

    for idx, task in enumerate(task_sequence):
        task_dir = os.path.join(data_dir, task)
        label = f"Task {idx+1}: {task}"

        if env is None:
            # First task: create env + initial KG
            env = AI2THOREnv(
                file_dir=task_dir,
                scene_id=scene_id,
                use_detic=use_detic,
                detic_score_thresh=detic_score_thresh,
            )
            env.reset()
            kg = env.get_initial_kg()
            env.n_rooms_visited = 0
        else:
            # Subsequent tasks: reload scene to initial state
            env.file_dir = task_dir
            env.reset()
            env.n_rooms_visited = 0
            if reset_kg:
                # No-KG baseline: discard accumulated knowledge
                kg = env.get_initial_kg()

        relations = _extract_goal_relations(task_dir, scene_id)
        task_graph = _build_task_graph(relations, kg)

        from kg_adapt.agent import KGAdaptAgent
        agent = KGAdaptAgent(
            schema=_build_schema(),
            kg=kg,
            llm_client=llm_client,
            llm_model=llm_model if llm_client else "none",
            max_outer_steps=60,
            max_inner_steps=20,
            max_search_distance_m=max_search_distance_m,
            distance_cost_scale=distance_cost_scale,
        )
        if llm_client is not None:
            agent.annotate_task(task, task_graph)
        route_counts = agent.preview_routes(task_graph)
        n_d = route_counts["direct"]
        n_u = route_counts["search"]

        t0 = time.time()
        result = agent.run(task_graph, env)
        elapsed = round(time.time() - t0, 2)

        metrics = {
            "label":         label,
            "task":          task,
            "scene_id":      scene_id,
            "completed":     result["completed"],
            "outer_steps":   result["outer_steps"],
            "n_d":           n_d,
            "n_u":           n_u,
            "rooms_visited": env.n_rooms_visited,
            "kg_edges":      len(kg._edges),
            "elapsed_s":     elapsed,
        }
        results.append(metrics)
        logger.info("%s → %s", label, metrics)

    env.close()
    return results


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _print_table(results: List[Dict], title: str) -> None:
    print(f"\n{'='*72}")
    print(f"  {title}")
    print(f"{'='*72}")
    print(f"{'Run/Task':<30} {'Done':>5} {'Steps':>6} {'D/U':>6} "
          f"{'Rooms':>6} {'KG edges':>9} {'Time(s)':>8}")
    print(f"{'-'*72}")
    for r in results:
        label = r.get("label", "?")[:29]
        done  = "✓" if r.get("completed") else "✗"
        print(
            f"{label:<30} {done:>5} {r.get('outer_steps','?'):>6} "
            f"{r.get('n_d','?')}/{r.get('n_u','?'):>3} "
            f"{r.get('rooms_visited','?'):>6} "
            f"{r.get('kg_edges','?'):>9} "
            f"{r.get('elapsed_s','?'):>8}"
        )
    print(f"{'='*72}")


# ---------------------------------------------------------------------------
# Experiment C: 3-task chain — KG-ADAPT (persistent) vs EPoG-LLM (no persistence)
# ---------------------------------------------------------------------------

CROSS_TASK_SEQUENCE = [
    "prepare_breakfast",
    "movie_and_snack_night",
]
MAIN_BENCHMARK_METHODS = ["KG-ADAPT", "New-KG"]
ABLATION_METHODS = ["KG-ADAPT", "New-KG", "No-LLM-prior", "No-DU", "No-decay"]


def _method_config(
    method: str,
    llm_client: Optional[Any],
    llm_model: str,
) -> Dict[str, Any]:
    return {
        # New-KG: fresh KG each task (ablates persistence); KG-ADAPT: persistent KG
        "reset_kg": method in ("Reset-KG", "New-KG"),
        "llm_client": None if method == "No-LLM-prior" else llm_client,
        "llm_model": llm_model if method != "No-LLM-prior" and llm_client is not None else "none",
        # No-DU / No-D: disable D-step routing (threshold=2.0 → always search)
        "direct_score_threshold": 2.0 if method in ("No-DU", "No-D") else 0.8,
        "staleness_lambda": 1.0 if method == "No-decay" else 0.9,
    }


def _run_epog_llm_task(task_dir: str, scene_id: int,
                       llm_client: Any, llm_model: str) -> Dict[str, Any]:
    """Run one EPoG-LLM task (no persistence). Returns metrics dict."""
    import time as _time
    from epog.algorithm.epog.EPoG import EPoG
    from epog.envs.proc_env import ProcEnv
    import epog.utils.gpt_helper as _gpt_mod
    import epog.algorithm.llm_prompt.object_room_location as _orl
    import epog.algorithm.llm_prompt.object_receptacle_location as _orecp
    import epog.algorithm.epog.planner_dynamic as _planner_mod
    import epog.algorithm.llm_prompt as _llm_prompt_pkg

    task = os.path.basename(task_dir)
    orig_chatgpt = _gpt_mod.ChatGPT

    def _patched_get_most_likely_room(object_category, room_list):
        resp = llm_client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": "You are a household robot. Reply with ONLY the room name, nothing else."},
                {"role": "user", "content": f"Which room is most likely to contain a {object_category}? Options: {room_list}. Reply with only the room name."},
            ],
        )
        answer = resp.choices[0].message.content.strip().strip('"').strip("'")
        for r in room_list:
            if r.lower() in answer.lower() or answer.lower() in r.lower():
                return r
        return room_list[0]

    def _patched_get_most_likely_receptacle(object_category, room, receptcle):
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

    try:
        import epog.utils.gpt_helper as _gpt_mod
        _orig_init = _gpt_mod.ChatGPT.__init__
        _gpt_mod.ChatGPT.__init__ = lambda self: None

        _orl.get_most_likely_room = _patched_get_most_likely_room
        _orecp.get_most_likely_receptacle = _patched_get_most_likely_receptacle
        _llm_prompt_pkg.get_most_likely_room = _patched_get_most_likely_room
        _llm_prompt_pkg.get_most_likely_receptacle = _patched_get_most_likely_receptacle
        _planner_mod.get_most_likely_room = _patched_get_most_likely_room
        _planner_mod.get_most_likely_receptacle = _patched_get_most_likely_receptacle

        env = ProcEnv(task_dir, scene_id)
        try:
            # Apply camera-based observation patch so EPoG cannot see objects
            # it hasn't physically scanned (same realism constraint as KG-ADAPT).
            import sys as _sys
            _exp_dir = os.path.dirname(os.path.abspath(__file__))
            if _exp_dir not in _sys.path:
                _sys.path.insert(0, _exp_dir)
            from long_horizon_comparison import _patch_epog_camera_observations
            _patch_epog_camera_observations(env, use_detic=False)
            epog_agent = EPoG(env, global_agent="llm", local_agent="expert", path_opt=False)
            t0 = _time.time()
            epog_agent.main_loop()
            elapsed = round(_time.time() - t0, 2)
            metrics_epog = epog_agent.eval()
            rooms_visited = sum(1 for v in epog_agent.room_visited.values() if v)
        finally:
            env.close()

        return {
            "task": task,
            "scene_id": scene_id,
            "completed": metrics_epog.success,
            "rooms_visited": rooms_visited,
            "distance_m": round(metrics_epog.moving_cost, 2),
            "elapsed_s": elapsed,
        }
    finally:
        # Restore ChatGPT.__init__
        try:
            import epog.utils.gpt_helper as _gpt_mod
            _gpt_mod.ChatGPT.__init__ = _orig_init
        except Exception:
            pass
        # Restore original LLM prompt functions
        try:
            from epog.algorithm.llm_prompt.object_room_location import get_most_likely_room as _orig_room
            from epog.algorithm.llm_prompt.object_receptacle_location import get_most_likely_receptacle as _orig_recep
            _orl.get_most_likely_room = _orig_room
            _orecp.get_most_likely_receptacle = _orig_recep
            _llm_prompt_pkg.get_most_likely_room = _orig_room
            _llm_prompt_pkg.get_most_likely_receptacle = _orig_recep
            _planner_mod.get_most_likely_room = _orig_room
            _planner_mod.get_most_likely_receptacle = _orig_recep
        except Exception:
            pass
        _gpt_mod.ChatGPT = orig_chatgpt


def run_cross_task_persistence(
    task_sequence: List[str],
    scene_id: int,
    data_dir: str = "data/task",
    llm_client: Optional[Any] = None,
    llm_model: str = "gpt-5",
    kg_save_dir: str = "data/kg_snapshots",
    use_detic: bool = False,
    detic_score_thresh: float = 0.15,
    distance_cost_scale: float = 1.0,
    max_search_distance_m: Optional[float] = None,
) -> Dict[str, List[Dict]]:
    """Run a task chain comparing KG-ADAPT (persistent KG) vs EPoG-LLM (no persistence).

    KG-ADAPT: env.reset() between tasks but KG object is kept → rooms_visited
              should decrease as KG accumulates knowledge.
    EPoG-LLM: fresh ProcEnv + EPoG each task → no memory, rooms_visited constant.
              (Legacy comparison. Use run_main_benchmark with KG-ADAPT/New-KG for
              the primary persistence ablation.)

    Returns dict with keys "KG-ADAPT" and "EPoG-LLM", each a list of per-task metrics.
    """
    from kg_adapt.env.ai2thor_env import AI2THOREnv
    from kg_adapt.agent import KGAdaptAgent

    results: Dict[str, List[Dict]] = {"KG-ADAPT": [], "EPoG-LLM": []}

    # ── KG-ADAPT: persistent KG ──────────────────────────────────────────────
    logger.info("=== Exp C [KG-ADAPT]: scene %d, %d tasks ===", scene_id, len(task_sequence))
    kg = None
    env = None
    for idx, task in enumerate(task_sequence):
        task_dir = os.path.join(data_dir, task)
        if env is None:
            env = AI2THOREnv(
                file_dir=task_dir,
                scene_id=scene_id,
                use_detic=use_detic,
                detic_score_thresh=detic_score_thresh,
            )
            env.reset()
            kg = env.get_initial_kg()
        else:
            env.file_dir = task_dir
            env.reset()
            # KG persists — do NOT reset kg
        env.n_rooms_visited = 0

        relations = _extract_goal_relations(task_dir, scene_id)
        task_graph = _build_task_graph(relations, kg)

        agent = KGAdaptAgent(
            schema=_build_schema(), kg=kg,
            llm_client=llm_client, llm_model=llm_model if llm_client else "none",
            max_outer_steps=60, max_inner_steps=20,
            max_search_distance_m=max_search_distance_m,
            distance_cost_scale=distance_cost_scale,
        )
        if llm_client is not None:
            agent.annotate_task(task, task_graph)
        route_counts = agent.preview_routes(task_graph)
        n_d = route_counts["direct"]
        n_u = route_counts["search"]
        t0 = time.time()
        result = agent.run(task_graph, env)
        elapsed = round(time.time() - t0, 2)

        m = {
            "task": task, "scene_id": scene_id,
            "completed": result["completed"],
            "rooms_visited": env.n_rooms_visited,
            "distance_m": round(env.get_total_distance(), 2),
            "n_d": n_d, "n_u": n_u,
            "kg_nodes": len(kg._nodes),
            "kg_edges": len(kg._edges),
            "elapsed_s": elapsed,
        }

        # Save KG snapshot after each task
        if kg_save_dir:
            os.makedirs(kg_save_dir, exist_ok=True)
            kg_path = os.path.join(
                kg_save_dir,
                f"expC_KG-ADAPT_scene{scene_id}_task{idx+1}_{task}_kg.json"
            )
            kg.save(kg_path)
            m["kg_snapshot"] = kg_path
            logger.info("KG snapshot → %s (%d nodes, %d edges)",
                        kg_path, len(kg._nodes), len(kg._edges))

        results["KG-ADAPT"].append(m)
        logger.info("KG-ADAPT task %d (%s): %s", idx + 1, task, m)

    if env is not None:
        env.close()

    # ── EPoG-LLM: no persistence ─────────────────────────────────────────────
    if llm_client is not None:
        logger.info("=== Exp C [EPoG-LLM]: scene %d, %d tasks ===", scene_id, len(task_sequence))
        for idx, task in enumerate(task_sequence):
            task_dir = os.path.join(data_dir, task)
            try:
                m = _run_epog_llm_task(task_dir, scene_id, llm_client, llm_model)
            except Exception as exc:
                logger.exception("EPoG-LLM task %d (%s) failed: %s", idx + 1, task, exc)
                m = {"task": task, "scene_id": scene_id, "completed": False,
                     "rooms_visited": 0, "distance_m": 0.0, "elapsed_s": 0.0,
                     "error": str(exc)}
            results["EPoG-LLM"].append(m)
            logger.info("EPoG-LLM task %d (%s): %s", idx + 1, task, m)

    return results


def _print_cross_task_table(results: Dict[str, List[Dict]], scene_id: int) -> None:
    """Print Exp C results as a table: task × method × rooms/dist."""
    tasks = [r["task"] for r in next(iter(results.values()))]
    print(f"\n{'='*80}")
    print(f"  Exp C: Cross-task persistence | scene {scene_id}")
    print(f"{'='*80}")
    print(f"{'Task':<28} {'Method':<14} {'Done':>5} {'Rooms':>6} {'Dist(m)':>8} {'D/U':>6} {'KGedges':>8} {'Time(s)':>8}")
    print("-" * 80)
    for idx, task in enumerate(tasks):
        for method, mrs in results.items():
            if idx >= len(mrs):
                continue
            r = mrs[idx]
            done = "✓" if r.get("completed") else "✗"
            du = f"{r.get('n_d','?')}/{r.get('n_u','?')}" if "n_d" in r else "—/—"
            kg_e = r.get("kg_edges", "—")
            print(f"{task[:27]:<28} {method:<14} {done:>5} {r.get('rooms_visited','?'):>6} "
                  f"{r.get('distance_m', 0.0):>8.1f} {du:>6} {str(kg_e):>8} {r.get('elapsed_s','?'):>8}")
        print()
    print("=" * 80)

    # Summary: rooms_visited trend for KG-ADAPT
    if "KG-ADAPT" in results:
        rooms = [r.get("rooms_visited", 0) for r in results["KG-ADAPT"]]
        print(f"\n  KG-ADAPT rooms_visited trend: {' → '.join(str(r) for r in rooms)}")
    if "New-KG" in results and results["New-KG"]:
        rooms_e = [r.get("rooms_visited", 0) for r in results["New-KG"]]
        print(f"  New-KG rooms_visited trend:   {' → '.join(str(r) for r in rooms_e)}")
    elif "EPoG-LLM" in results and results["EPoG-LLM"]:
        rooms_e = [r.get("rooms_visited", 0) for r in results["EPoG-LLM"]]
        print(f"  EPoG-LLM rooms_visited trend: {' → '.join(str(r) for r in rooms_e)}")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass


def _load_scene_ids(task_dir: str) -> List[int]:
    scene_list_path = os.path.join(task_dir, "scene_list.json")
    if not os.path.exists(scene_list_path):
        return []
    with open(scene_list_path) as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "scene_id" in raw:
        return [int(x) for x in raw["scene_id"]]
    if isinstance(raw, list):
        return [int(x) for x in raw]
    return []


def _resolve_main_scenes(
    task_sequence: List[str],
    data_dir: str,
    scene_ids_arg: str,
    max_scenes: int,
) -> List[int]:
    if scene_ids_arg:
        return [int(x.strip()) for x in scene_ids_arg.split(",") if x.strip()]

    scene_sets = []
    for task in task_sequence:
        task_dir = os.path.join(data_dir, task)
        ids = _load_scene_ids(task_dir)
        if ids:
            scene_sets.append(set(ids))
    if not scene_sets:
        return []
    shared = sorted(set.intersection(*scene_sets))
    return shared[:max_scenes]


def _kg_memory_snapshot(kg: Any, direct_threshold: float = 0.8) -> Dict[str, Any]:
    object_edges = []
    confident_objects = 0
    for node in kg.get_all_nodes():
        if node.type != "object":
            continue
        best_edge, best_score = kg.best_location(node.id)
        if best_edge is not None:
            object_edges.append(best_score)
            if best_score >= direct_threshold:
                confident_objects += 1
    avg_conf = sum(object_edges) / len(object_edges) if object_edges else 0.0
    return {
        "avg_best_memory_confidence": round(avg_conf, 3),
        "confident_objects": confident_objects,
        "n_objects_with_memory": len(object_edges),
    }


def _run_sequence_method(
    task_sequence: List[str],
    scene_id: int,
    method: str,
    data_dir: str,
    seed: int,
    llm_client: Optional[Any],
    llm_model: str,
    kg_save_dir: Optional[str],
    use_detic: bool,
    detic_score_thresh: float,
    distance_cost_scale: float,
    max_search_distance_m: Optional[float],
    exclude_object_categories: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Run one persistent-memory sequence for one method/scene/seed."""
    from kg_adapt.agent import KGAdaptAgent
    from kg_adapt.env.ai2thor_env import AI2THOREnv

    _set_seed(seed)
    cfg = _method_config(method, llm_client=llm_client, llm_model=llm_model)
    reset_kg = cfg["reset_kg"]
    method_llm_client = cfg["llm_client"]
    method_llm_model = cfg["llm_model"]
    direct_score_threshold = cfg["direct_score_threshold"]
    staleness_lambda = cfg["staleness_lambda"]
    kg = None
    env = None
    per_task: List[Dict[str, Any]] = []

    for idx, task in enumerate(task_sequence):
        task_dir = os.path.join(data_dir, task)
        if env is None:
            env = AI2THOREnv(
                file_dir=task_dir,
                scene_id=scene_id,
                use_detic=use_detic,
                detic_score_thresh=detic_score_thresh,
            )
            env.reset()
        else:
            env.file_dir = task_dir
            env.reset()
        env.n_rooms_visited = 0

        if kg is None or reset_kg:
            kg = env.get_initial_kg()

        relations = _extract_goal_relations(
            task_dir,
            scene_id,
            exclude_object_categories=exclude_object_categories,
        )
        task_graph = _build_task_graph(relations, kg)
        agent = KGAdaptAgent(
            schema=_build_schema(),
            kg=kg,
            llm_client=method_llm_client,
            llm_model=method_llm_model,
            direct_score_threshold=direct_score_threshold,
            max_outer_steps=60,
            max_inner_steps=20,
            max_search_distance_m=max_search_distance_m,
            distance_cost_scale=distance_cost_scale,
        )
        if method_llm_client is not None:
            agent.annotate_task(task, task_graph)
        route_counts = agent.preview_routes(task_graph)

        t0 = time.time()
        result = agent.run(task_graph, env, staleness_lambda=staleness_lambda)
        elapsed = round(time.time() - t0, 2)
        memory_stats = _kg_memory_snapshot(kg)
        task_metrics = {
            "task": task,
            "scene_id": scene_id,
            "seed": seed,
            "method": method,
            "completed": result["completed"],
            "outer_steps": result["outer_steps"],
            "rooms_visited": env.n_rooms_visited,
            "distance_m": round(env.get_total_distance(), 2),
            "n_direct": route_counts["direct"],
            "n_search": route_counts["search"],
            "route_reasons": result.get("route_reasons", {}),
            "kg_nodes": len(kg._nodes),
            "kg_edges": len(kg._edges),
            "elapsed_s": elapsed,
            "staleness_lambda": staleness_lambda,
            "direct_score_threshold": direct_score_threshold,
            "llm_prior_enabled": method_llm_client is not None,
            **memory_stats,
        }

        if kg_save_dir:
            os.makedirs(kg_save_dir, exist_ok=True)
            snapshot_path = os.path.join(
                kg_save_dir,
                f"main_{method}_scene{scene_id}_seed{seed}_task{idx+1}_{task}.json",
            )
            kg.save(snapshot_path)
            task_metrics["kg_snapshot"] = snapshot_path

        per_task.append(task_metrics)

    if env is not None:
        env.close()

    total_direct = sum(item["n_direct"] for item in per_task)
    total_search = sum(item["n_search"] for item in per_task)
    total_steps = total_direct + total_search
    room_trend = [item["rooms_visited"] for item in per_task]
    summary = {
        "method": method,
        "scene_id": scene_id,
        "seed": seed,
        "sequence_success": all(item["completed"] for item in per_task),
        "task_sequence": list(task_sequence),
        "total_rooms_visited": sum(room_trend),
        "total_distance_m": round(sum(item["distance_m"] for item in per_task), 2),
        "total_elapsed_s": round(sum(item["elapsed_s"] for item in per_task), 2),
        "total_direct_steps": total_direct,
        "total_search_steps": total_search,
        "direct_step_ratio": round(total_direct / total_steps, 3) if total_steps > 0 else 0.0,
        "rooms_trend": room_trend,
        "monotonic_room_trend": all(a >= b for a, b in zip(room_trend, room_trend[1:])),
        "final_kg_nodes": per_task[-1]["kg_nodes"] if per_task else 0,
        "final_kg_edges": per_task[-1]["kg_edges"] if per_task else 0,
        "final_avg_best_memory_confidence": (
            per_task[-1]["avg_best_memory_confidence"] if per_task else 0.0
        ),
        "per_task": per_task,
    }
    return summary


def _aggregate_main_runs(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault(run["method"], []).append(run)

    aggregate: Dict[str, Dict[str, Any]] = {}
    for method, method_runs in grouped.items():
        n = len(method_runs)
        per_task = [task for run in method_runs for task in run.get("per_task", [])]
        aggregate[method] = {
            "n_runs": n,
            "sequence_success_rate": round(
                sum(1.0 if run["sequence_success"] else 0.0 for run in method_runs) / n, 3
            ),
            "task_success_rate": round(
                (
                    sum(1.0 if task["completed"] else 0.0 for task in per_task) / len(per_task)
                    if per_task else 0.0
                ),
                3,
            ),
            "avg_total_rooms_visited": round(
                sum(run["total_rooms_visited"] for run in method_runs) / n, 2
            ),
            "avg_total_distance_m": round(
                sum(run["total_distance_m"] for run in method_runs) / n, 2
            ),
            "avg_direct_step_ratio": round(
                sum(run["direct_step_ratio"] for run in method_runs) / n, 3
            ),
            "avg_final_memory_confidence": round(
                sum(run["final_avg_best_memory_confidence"] for run in method_runs) / n, 3
            ),
            "monotonic_room_trend_rate": round(
                sum(1.0 if run["monotonic_room_trend"] else 0.0 for run in method_runs) / n, 3
            ),
        }
    return aggregate


def _save_main_benchmark_artifact(
    artifact: Dict[str, Any],
    output_dir: str,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"main_benchmark_{ts}.json")
    with open(path, "w") as f:
        json.dump(artifact, f, indent=2)
    return path


def _print_main_benchmark_table(artifact: Dict[str, Any]) -> None:
    print(f"\n{'='*96}")
    print("  Main Benchmark | Persistent scene memory across task sequences")
    print(f"{'='*96}")
    print(
        f"{'Method':<16} {'Runs':>6} {'SeqSR':>8} {'TaskSR':>8} {'AvgRooms':>10} "
        f"{'AvgDist(m)':>12} {'DirectRatio':>12} {'AvgMemConf':>12} {'MonoTrend':>11}"
    )
    print("-" * 96)
    for method in artifact.get("methods", MAIN_BENCHMARK_METHODS):
        stats = artifact["aggregate"].get(method)
        if not stats:
            continue
        print(
            f"{method:<16} {stats['n_runs']:>6} {stats['sequence_success_rate']:>8.3f} "
            f"{stats['task_success_rate']:>8.3f} "
            f"{stats['avg_total_rooms_visited']:>10.2f} {stats['avg_total_distance_m']:>12.2f} "
            f"{stats['avg_direct_step_ratio']:>12.3f} {stats['avg_final_memory_confidence']:>12.3f} "
            f"{stats['monotonic_room_trend_rate']:>11.3f}"
        )
    print("=" * 96)
    print(
        f"  Tasks: {artifact['task_sequence']} | Scenes: {artifact['scene_ids']} | Seeds: {artifact['seeds']}"
    )
    print(f"  Artifact: {artifact['artifact_path']}")


def run_main_benchmark(
    task_sequence: List[str],
    scene_ids: List[int],
    seeds: List[int],
    data_dir: str = "data/task",
    llm_client: Optional[Any] = None,
    llm_model: str = "gpt-5",
    output_dir: str = "temp",
    kg_save_dir: str = "data/kg_snapshots",
    use_detic: bool = False,
    detic_score_thresh: float = 0.15,
    distance_cost_scale: float = 1.0,
    max_search_distance_m: Optional[float] = None,
    methods: Optional[List[str]] = None,
    exclude_object_categories: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    methods = methods or list(MAIN_BENCHMARK_METHODS)
    runs: List[Dict[str, Any]] = []
    for method in methods:
        for seed in seeds:
            for scene_id in scene_ids:
                logger.info(
                    "=== Main Benchmark: method=%s scene=%d seed=%d tasks=%s ===",
                    method, scene_id, seed, task_sequence,
                )
                runs.append(
                    _run_sequence_method(
                        task_sequence=task_sequence,
                        scene_id=scene_id,
                        method=method,
                        data_dir=data_dir,
                        seed=seed,
                        llm_client=llm_client,
                        llm_model=llm_model,
                        kg_save_dir=kg_save_dir,
                        use_detic=use_detic,
                        detic_score_thresh=detic_score_thresh,
                        distance_cost_scale=distance_cost_scale,
                        max_search_distance_m=max_search_distance_m,
                        exclude_object_categories=exclude_object_categories,
                    )
                )

    artifact = {
        "benchmark": "persistent_scene_memory",
        "methods": list(methods),
        "task_sequence": list(task_sequence),
        "scene_ids": list(scene_ids),
        "seeds": list(seeds),
        "runs": runs,
        "aggregate": _aggregate_main_runs(runs),
        "excluded_object_categories": sorted(exclude_object_categories or set()),
    }
    artifact_path = _save_main_benchmark_artifact(artifact, output_dir=output_dir)
    artifact["artifact_path"] = artifact_path
    return artifact


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="KG-ADAPT persistent KG experiments and main benchmark"
    )
    parser.add_argument("--real-llm", action="store_true",
                        help="Use real LLM API (OPENAI_API_KEY / DEEPSEEK_API_KEY)")
    parser.add_argument("--exp", default="main",
                        help="Which experiments to run: main, ablation, a, b, c, or all (default: main)")
    parser.add_argument("--scene", type=int, default=4,
                        help="Scene ID for Exp A and C (default: 4)")
    parser.add_argument("--data-dir", default="data/task")
    parser.add_argument("--tasks", default=",".join(CROSS_TASK_SEQUENCE),
                        help="Comma-separated task sequence for main benchmark")
    parser.add_argument("--scenes", default="",
                        help="Comma-separated scene IDs for main benchmark; if empty use shared scenes")
    parser.add_argument("--max-scenes", type=int, default=3,
                        help="Max shared scenes to use when --scenes is omitted")
    parser.add_argument("--seeds", default="1",
                        help="Comma-separated seeds for main benchmark")
    parser.add_argument("--output-dir", default="temp",
                        help="Directory for main benchmark JSON artifacts")
    parser.add_argument("--use-detic", action="store_true",
                        help="Use Detic confidence instead of oracle visibility")
    parser.add_argument("--detic-score-thresh", type=float, default=0.15,
                        help="Detection threshold passed to Detic")
    parser.add_argument("--distance-cost-scale", type=float, default=1.0,
                        help="Multiplier for A* navigation distance in local POMDP reward")
    parser.add_argument("--max-search-distance-m", type=float, default=30.0,
                        help="Stop anchor-local search once cumulative local distance exceeds this budget")
    parser.add_argument("--exclude-categories", default="Potato,Watch",
                        help="Comma-separated object categories to exclude from goal evaluation")
    args = parser.parse_args()

    data_dir = args.data_dir
    run_exp = args.exp.lower()
    task_sequence = [task.strip() for task in args.tasks.split(",") if task.strip()]
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    exclude_object_categories = {
        item.strip() for item in args.exclude_categories.split(",") if item.strip()
    }

    # Build LLM client
    llm_client = None
    llm_model = "gpt-5"
    if args.real_llm:
        from openai import OpenAI
        import os as _os
        base_url = _os.environ.get("OPENAI_BASE_URL", "https://toapis.com/v1")
        api_key = (
            _os.environ.get("DEEPSEEK_API_KEY")
            or _os.environ.get("OPENAI_API_KEY")
            or "sk-Akxfqns3yu893SxhzeAM4nzM528IcJoI107ZiroMYiaGKb1W"
        )
        llm_client = OpenAI(api_key=api_key, base_url=base_url)
        print(f"  LLM: real ({base_url}, model={llm_model})")
    else:
        print("  LLM: none (KG-ADAPT uses heuristic room ranking)")

    print("\n" + "#" * 72)
    print("# KG-ADAPT: Persistent Knowledge Graph across Tasks")
    print("# Key metric: rooms_visited drops as KG accumulates knowledge")
    print("#" * 72)

    if run_exp in ("main", "all"):
        print("\n\n── Main Benchmark: KG-ADAPT vs New-KG (persistent vs fresh KG) ──")
        scene_ids = _resolve_main_scenes(
            task_sequence=task_sequence,
            data_dir=data_dir,
            scene_ids_arg=args.scenes,
            max_scenes=args.max_scenes,
        )
        if not scene_ids:
            print(f"  No shared scenes found for tasks {task_sequence} under {data_dir}")
        else:
            artifact = run_main_benchmark(
                task_sequence=task_sequence,
                scene_ids=scene_ids,
                seeds=seeds,
                data_dir=data_dir,
                llm_client=llm_client,
                llm_model=llm_model,
                output_dir=args.output_dir,
                use_detic=args.use_detic,
                detic_score_thresh=args.detic_score_thresh,
                distance_cost_scale=args.distance_cost_scale,
                max_search_distance_m=args.max_search_distance_m,
                exclude_object_categories=exclude_object_categories,
            )
            _print_main_benchmark_table(artifact)

    if run_exp in ("ablation", "all"):
        print("\n\n── Ablation Benchmark: KG-ADAPT / New-KG / No-LLM-prior / No-DU / No-decay ──")
        scene_ids = _resolve_main_scenes(
            task_sequence=task_sequence,
            data_dir=data_dir,
            scene_ids_arg=args.scenes,
            max_scenes=args.max_scenes,
        )
        if not scene_ids:
            print(f"  No shared scenes found for tasks {task_sequence} under {data_dir}")
        else:
            artifact = run_main_benchmark(
                task_sequence=task_sequence,
                scene_ids=scene_ids,
                seeds=seeds,
                data_dir=data_dir,
                llm_client=llm_client,
                llm_model=llm_model,
                output_dir=args.output_dir,
                use_detic=args.use_detic,
                detic_score_thresh=args.detic_score_thresh,
                distance_cost_scale=args.distance_cost_scale,
                max_search_distance_m=args.max_search_distance_m,
                methods=ABLATION_METHODS,
                exclude_object_categories=exclude_object_categories,
            )
            _print_main_benchmark_table(artifact)

    # ── Experiment A: same task × 2, reset scene, keep KG ──────────────────
    if run_exp in ("all", "a"):
        print("\n\n── Experiment A: Same task repeated (scene reset) ──")
        a_results = experiment_a(
            "prepare_breakfast",
            scene_id=args.scene,
            data_dir=data_dir,
            llm_client=llm_client,
            llm_model=llm_model,
            use_detic=args.use_detic,
            detic_score_thresh=args.detic_score_thresh,
            distance_cost_scale=args.distance_cost_scale,
            max_search_distance_m=args.max_search_distance_m,
        )
        _print_table(a_results, f"Exp A | prepare_breakfast | scene {args.scene}")
        kg_adapt = a_results[:2]
        no_kg    = a_results[2:]
        print(f"\n  KG-ADAPT : rooms_visited {kg_adapt[0]['rooms_visited']} → "
              f"{kg_adapt[1]['rooms_visited']}  "
              f"| D-steps {kg_adapt[0]['n_d']} → {kg_adapt[1]['n_d']}")
        print(f"  New-KG   : rooms_visited {no_kg[0]['rooms_visited']} → "
              f"{no_kg[1]['rooms_visited']}  "
              f"| D-steps {no_kg[0]['n_d']} → {no_kg[1]['n_d']}  (no learning)")

    # ── Experiment B: cross-task, scene 69, breakfast → movie ──────────────
    if run_exp in ("all", "b"):
        print("\n\n── Experiment B: Cross-task (shared scene, KG persists vs reset) ──")
        b_kg = experiment_b(
            ["prepare_breakfast", "movie_and_snack_night"],
            scene_id=69, data_dir=data_dir,
            llm_client=llm_client,
            llm_model=llm_model,
            use_detic=args.use_detic,
            detic_score_thresh=args.detic_score_thresh,
            distance_cost_scale=args.distance_cost_scale,
            max_search_distance_m=args.max_search_distance_m,
        )
        b_nokg = experiment_b(
            ["prepare_breakfast", "movie_and_snack_night"],
            scene_id=69, data_dir=data_dir, reset_kg=True,
            llm_client=llm_client,
            llm_model=llm_model,
            use_detic=args.use_detic,
            detic_score_thresh=args.detic_score_thresh,
            distance_cost_scale=args.distance_cost_scale,
            max_search_distance_m=args.max_search_distance_m,
        )
        for r in b_kg:
            r["label"] = "KG-ADAPT  " + r["label"]
        for r in b_nokg:
            r["label"] = "New-KG    " + r["label"]
        _print_table(b_kg + b_nokg,
                     "Exp B | scene 69 | breakfast → movie_and_snack_night")
        print(f"\n  KG-ADAPT : Task1 rooms={b_kg[0]['rooms_visited']}  "
              f"Task2 rooms={b_kg[1]['rooms_visited']}  "
              f"Task2 D-steps={b_kg[1]['n_d']}")
        print(f"  New-KG   : Task1 rooms={b_nokg[0]['rooms_visited']}  "
              f"Task2 rooms={b_nokg[1]['rooms_visited']}  "
              f"Task2 D-steps={b_nokg[1]['n_d']}  (no learning)")

        # Extended: 3-task chain
        print("\n\n── Experiment B (extended): 3-task chain on scene 69 ──")
        if os.path.exists(os.path.join(data_dir, "prepare_bath", "scene_list.json")):
            b3_kg = experiment_b(
                ["prepare_breakfast", "movie_and_snack_night", "prepare_bath"],
                scene_id=69, data_dir=data_dir,
                llm_client=llm_client,
                llm_model=llm_model,
                use_detic=args.use_detic,
                detic_score_thresh=args.detic_score_thresh,
                distance_cost_scale=args.distance_cost_scale,
                max_search_distance_m=args.max_search_distance_m,
            )
            b3_nokg = experiment_b(
                ["prepare_breakfast", "movie_and_snack_night", "prepare_bath"],
                scene_id=69, data_dir=data_dir, reset_kg=True,
                llm_client=llm_client,
                llm_model=llm_model,
                use_detic=args.use_detic,
                detic_score_thresh=args.detic_score_thresh,
                distance_cost_scale=args.distance_cost_scale,
                max_search_distance_m=args.max_search_distance_m,
            )
            for r in b3_kg:
                r["label"] = "KG-ADAPT  " + r["label"]
            for r in b3_nokg:
                r["label"] = "New-KG    " + r["label"]
            _print_table(b3_kg + b3_nokg, "Exp B (3-task) | scene 69")
        else:
            print("  (prepare_bath data not found, skipping)")

    # ── Experiment C: task chain, KG-ADAPT vs EPoG-LLM (legacy comparison) ──
    if run_exp in ("all", "c"):
        print("\n\n── Experiment C: Cross-task persistence (KG-ADAPT vs EPoG-LLM) ──")
        valid_tasks = [
            t for t in CROSS_TASK_SEQUENCE
            if os.path.exists(os.path.join(data_dir, t))
        ]
        if len(valid_tasks) < 2:
            print(f"  Not enough task data found under {data_dir}, skipping Exp C")
        else:
            c_results = run_cross_task_persistence(
                valid_tasks, scene_id=args.scene,
                data_dir=data_dir,
                llm_client=llm_client, llm_model=llm_model,
                use_detic=args.use_detic,
                detic_score_thresh=args.detic_score_thresh,
                distance_cost_scale=args.distance_cost_scale,
                max_search_distance_m=args.max_search_distance_m,
            )
            _print_cross_task_table(c_results, args.scene)


if __name__ == "__main__":
    main()
