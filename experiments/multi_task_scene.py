"""Multi-task sequential execution with persistent KG.

Demonstrates the core KG-ADAPT value proposition: a shared KnowledgeGraph
accumulates object-location knowledge across tasks, turning expensive room-
search U-steps into fast PDDL D-steps in later tasks.

Two experiments
---------------
A. Same-task repeat (scene reset, KG kept):
   Run 1: fresh partial KG → U-steps, search all rooms → complete
   Reset scene to initial state (reload ProcEnv), keep KG
   Run 2: enriched KG → D-steps, 0 rooms searched → complete faster

B. Cross-task in same scene (no reset between tasks):
   Task 1 (prepare_breakfast): build KG while searching rooms
   Task 2 (movie_and_snack_night): shared objects (Bread, Plate) already
     in KG → those steps become D-steps; only new objects need U-step

Usage:
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/multi_task_scene.py
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers (shared with run_epog_scenes.py)
# ---------------------------------------------------------------------------

def _extract_goal_relations(task_dir: str, scene_id: int) -> List[tuple]:
    from epog.envs.graph import SceneGraph
    scene_sub = os.path.join(task_dir, f"scene_{scene_id}")
    scene_json = os.path.join(scene_sub, f"{scene_id}_scene.json")
    with open(scene_json) as f:
        scene = json.load(f)
    start_g = SceneGraph("start", scene, scene_sub, file_name=f"{scene_id}_start.json")
    goal_g  = SceneGraph("goal",  scene, scene_sub, file_name=f"{scene_id}_goal.json")
    relations = []
    for child_id, goal_edge in goal_g.edge_dict.items():
        if child_id in start_g.edge_dict:
            if start_g.edge_dict[child_id].parent_id != goal_edge.parent_id:
                relations.append((child_id, goal_edge.relation_type, goal_edge.parent_id))
    return relations


def _build_task_graph(relations: List[tuple], kg: Any, theta: float = 0.8) -> Any:
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag
    steps = []
    for i, (child_id_raw, rel_type, parent_id_raw) in enumerate(relations):
        child_id, parent_id = str(child_id_raw), str(parent_id_raw)
        child_known = bool(kg.get_edges(child_id)) if kg is not None else False
        certainty = 1.0 if child_known else 0.0
        tag  = PredicateTag(name=rel_type, certainty=certainty, theta=theta)
        step = TaskStep(
            id=f"step_{i}_{rel_type}_{child_id}_to_{parent_id}",
            goal_conditions=[f"{rel_type}({child_id},{parent_id})"],
            tag=tag,
        )
        steps.append(step)
    return TaskGraph(steps=steps)


def _build_schema():
    from kg_adapt.tagger.human_schema import HumanSchema
    return HumanSchema(deterministic_candidates=["on", "in", "near"],
                       always_uncertain=[], ontology={})


def _run_one_task(task_dir: str, scene_id: int, kg: Any,
                  env=None, label: str = "") -> Dict[str, Any]:
    """Run a single task. Creates/reuses env, returns metrics + env + kg.

    kg=None, env=None  → fresh env + fresh KG  (first run)
    kg=kg,   env=env   → reuse env + reuse KG  (KG-ADAPT: persistent KG)
    kg=None, env=env   → reuse env + fresh KG  (No-KG baseline: reset KG each run)
    """
    from kg_adapt.agent import KGAdaptAgent
    from kg_adapt.env.ai2thor_env import AI2THOREnv

    if env is None:
        env = AI2THOREnv(file_dir=task_dir, scene_id=scene_id)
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
    n_d = sum(1 for s in task_graph.steps if s.label == "D")
    n_u = sum(1 for s in task_graph.steps if s.label == "U")

    agent = KGAdaptAgent(schema=_build_schema(), kg=kg,
                         max_outer_steps=50, max_inner_steps=20)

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
        "kg_edges":      len(kg._edges),
        "elapsed_s":     elapsed,
    }
    logger.info("%s → %s", label, metrics)
    return metrics, env, kg


# ---------------------------------------------------------------------------
# Experiment A: same task repeated (reset scene, keep KG)
# ---------------------------------------------------------------------------

def experiment_a(task: str, scene_id: int, data_dir: str = "data/task") -> List[Dict]:
    """Run same task twice under two conditions:

    KG-ADAPT: KG persists across runs → Run 2 should have more D-steps, fewer rooms visited.
    No-KG:    KG reset each run      → Run 2 identical to Run 1 (no learning).
    """
    task_dir = os.path.join(data_dir, task)

    # ── KG-ADAPT: keep KG between runs ──────────────────────────────────────
    logger.info("=== Experiment A [KG-ADAPT]: %s scene %d (×2, keep KG) ===",
                task, scene_id)
    m1, env, kg = _run_one_task(task_dir, scene_id, kg=None,
                                label="KG-ADAPT  Run 1 (fresh KG)")
    m2, env, kg = _run_one_task(task_dir, scene_id, kg=kg, env=env,
                                label="KG-ADAPT  Run 2 (enriched KG)")
    env.close()

    # ── No-KG baseline: reset KG each run ───────────────────────────────────
    logger.info("=== Experiment A [No-KG]: %s scene %d (×2, reset KG) ===",
                task, scene_id)
    m3, env2, _ = _run_one_task(task_dir, scene_id, kg=None,
                                label="No-KG     Run 1 (fresh KG)")
    m4, env2, _ = _run_one_task(task_dir, scene_id, kg=None, env=env2,
                                label="No-KG     Run 2 (reset KG)")
    env2.close()

    return [m1, m2, m3, m4]


# ---------------------------------------------------------------------------
# Experiment B: cross-task in same scene (no reset between tasks)
# ---------------------------------------------------------------------------

def experiment_b(task_sequence: List[str], scene_id: int,
                 data_dir: str = "data/task",
                 reset_kg: bool = False) -> List[Dict]:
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
            env = AI2THOREnv(file_dir=task_dir, scene_id=scene_id)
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
        n_d = sum(1 for s in task_graph.steps if s.label == "D")
        n_u = sum(1 for s in task_graph.steps if s.label == "U")

        from kg_adapt.agent import KGAdaptAgent
        agent = KGAdaptAgent(schema=_build_schema(), kg=kg,
                             max_outer_steps=50, max_inner_steps=20)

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
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    data_dir = "data/task"

    print("\n" + "#" * 72)
    print("# KG-ADAPT: Persistent Knowledge Graph across Tasks")
    print("# Key metric: rooms_visited drops as KG accumulates knowledge")
    print("#" * 72)

    # ── Experiment A: same task × 2, reset scene, keep KG ──────────────────
    print("\n\n── Experiment A: Same task repeated (scene reset) ──")
    a_results = experiment_a("prepare_breakfast", scene_id=4)
    _print_table(a_results,
                 "Exp A | prepare_breakfast | scene 4")

    kg_adapt = a_results[:2]
    no_kg    = a_results[2:]
    print(f"\n  KG-ADAPT : rooms_visited {kg_adapt[0]['rooms_visited']} → "
          f"{kg_adapt[1]['rooms_visited']}  "
          f"| D-steps {kg_adapt[0]['n_d']} → {kg_adapt[1]['n_d']}")
    print(f"  No-KG    : rooms_visited {no_kg[0]['rooms_visited']} → "
          f"{no_kg[1]['rooms_visited']}  "
          f"| D-steps {no_kg[0]['n_d']} → {no_kg[1]['n_d']}  (no learning)")

    # ── Experiment B: cross-task, scene 69, breakfast → movie ──────────────
    print("\n\n── Experiment B: Cross-task (shared scene, KG persists vs reset) ──")

    b_kg = experiment_b(
        ["prepare_breakfast", "movie_and_snack_night"],
        scene_id=69,
    )
    b_nokg = experiment_b(
        ["prepare_breakfast", "movie_and_snack_night"],
        scene_id=69,
        reset_kg=True,
    )
    for r in b_kg:
        r["label"] = "KG-ADAPT  " + r["label"]
    for r in b_nokg:
        r["label"] = "No-KG     " + r["label"]
    _print_table(b_kg + b_nokg,
                 "Exp B | scene 69 | breakfast → movie_and_snack_night")

    print(f"\n  KG-ADAPT : Task1 rooms={b_kg[0]['rooms_visited']}  "
          f"Task2 rooms={b_kg[1]['rooms_visited']}  "
          f"Task2 D-steps={b_kg[1]['n_d']}")
    print(f"  No-KG    : Task1 rooms={b_nokg[0]['rooms_visited']}  "
          f"Task2 rooms={b_nokg[1]['rooms_visited']}  "
          f"Task2 D-steps={b_nokg[1]['n_d']}  (no learning)")

    # ── Experiment B extended: 3-task chain, scene 69 ──────────────────────
    print("\n\n── Experiment B (extended): 3-task chain on scene 69 ──")
    if os.path.exists(os.path.join(data_dir, "prepare_bath", "scene_list.json")):
        b3_kg = experiment_b(
            ["prepare_breakfast", "movie_and_snack_night", "prepare_bath"],
            scene_id=69,
        )
        b3_nokg = experiment_b(
            ["prepare_breakfast", "movie_and_snack_night", "prepare_bath"],
            scene_id=69,
            reset_kg=True,
        )
        for r in b3_kg:
            r["label"] = "KG-ADAPT  " + r["label"]
        for r in b3_nokg:
            r["label"] = "No-KG     " + r["label"]
        _print_table(b3_kg + b3_nokg, "Exp B (3-task) | scene 69")


if __name__ == "__main__":
    main()
