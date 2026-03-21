"""Detic Perception Experiment: KG-ADAPT with real visual detection.

Validates the core property of KG-ADAPT under real perceptual uncertainty:
  - Detic detection confidence → KG edge weight
  - KG edge weight → D/U routing (high confidence = D-step, low = U-step)
  - POMDP handles uncertain objects; PDDL handles confident ones

Three methods compared:
  1. Oracle          : full KG (weight=1.0), all D-steps — upper bound
  2. KG-ADAPT+Detic  : empty initial KG, Detic writes weights during execution,
                       recalibrate() upgrades U→D after each successful U-step
  3. No-Detic        : empty initial KG, oracle visibility, adaptive D/U (ablation)

Key metric: SR%, rooms_visited, D-step ratio (how many steps routed as D)
Core claim: Detic confidence → KG edge weight → dynamic D/U routing during execution

Usage:
    unset ALL_PROXY all_proxy
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/detic_perception_experiment.py --real-llm

    # Fast mock-LLM version:
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/detic_perception_experiment.py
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

TASKS_SCENES = [
    ("prepare_breakfast",  4),
    ("prepare_breakfast", 69),
    ("prepare_breakfast", 134),
]

SEMANTIC_ORDER: Dict[str, List[str]] = {
    "Apple":         ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Bread":         ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Fork":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Plate":         ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "RemoteControl": ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "AlarmClock":    ["Bedroom", "Kitchen", "LivingRoom", "Bathroom"],
    "Laptop":        ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "Pencil":        ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_llm() -> Any:
    mock = MagicMock()
    def _create(**kwargs):
        content = kwargs["messages"][0]["content"] if kwargs.get("messages") else ""
        if "rank" in content.lower() or "Rank" in content:
            obj_cat = "unknown"
            for line in content.split("\n"):
                if "'" in line and ("find" in line.lower() or "Object" in line):
                    parts = line.split("'")
                    if len(parts) >= 2:
                        obj_cat = parts[1]
                        break
            ranked = SEMANTIC_ORDER.get(obj_cat, [])
            try:
                after = content.split("Available rooms:")[1].split("\n")[0].strip()
                available = json.loads(after)
                ordered = [r for r in ranked if r in available]
                remaining = [r for r in available if r not in ordered]
                ranked = ordered + remaining
            except Exception:
                pass
            resp = MagicMock()
            resp.choices[0].message.content = json.dumps(ranked)
            return resp
        resp = MagicMock()
        resp.choices[0].message.content = "[]"
        return resp
    mock.chat.completions.create.side_effect = _create
    return mock


def _build_schema():
    from kg_adapt.tagger.human_schema import HumanSchema
    return HumanSchema(
        deterministic_candidates=["on", "in", "near"],
        always_uncertain=[],
        ontology={},
    )


def _extract_goal_relations(task_dir: str, scene_id: int) -> List[tuple]:
    from epog.envs.graph import SceneGraph
    scene_sub = os.path.join(task_dir, f"scene_{scene_id}")
    with open(os.path.join(scene_sub, f"{scene_id}_scene.json")) as f:
        scene = json.load(f)
    start_g = SceneGraph("start", scene, scene_sub, file_name=f"{scene_id}_start.json")
    goal_g  = SceneGraph("goal",  scene, scene_sub, file_name=f"{scene_id}_goal.json")
    return [
        (cid, ge.relation_type, ge.parent_id)
        for cid, ge in goal_g.edge_dict.items()
        if cid in start_g.edge_dict
        and start_g.edge_dict[cid].parent_id != ge.parent_id
    ]


def _build_task_graph(relations, kg, force_label=None, detic_theta: float = 0.5):
    """Build TaskGraph.

    force_label='D' → all D-steps
    force_label=None → adaptive:
        - KG has edge AND best weight >= detic_theta → D
        - else → U
    """
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag

    steps = []
    for i, (cid, rel, pid) in enumerate(relations):
        cid_s, pid_s = str(cid), str(pid)
        if force_label == "D":
            certainty = 1.0
            route_policy = "direct"
        else:
            edges = kg.get_edges(cid_s) if kg else []
            if edges:
                best_w = max(e.weight for e in edges)
                # Use Detic weight as certainty: high confidence → D, low → U
                certainty = best_w
            else:
                certainty = 0.0
            route_policy = "auto"
        tag = PredicateTag(name=rel, certainty=certainty)
        steps.append(TaskStep(
            id=f"s{i}_{rel}_{cid_s}_{pid_s}",
            goal_conditions=[f"{rel}({cid_s},{pid_s})"],
            tag=tag,
            route_policy=route_policy,
        ))
    return TaskGraph(steps=steps)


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
    n_d_steps: int
    n_u_steps: int
    n_goals: int
    elapsed_s: float
    detic_weights: Dict[str, float] = field(default_factory=dict)  # obj_id → weight
    error: str = ""



def run_method(
    task_dir: str,
    scene_id: int,
    method: str,
    llm_client: Optional[Any] = None,
    llm_model: str = "gpt-5",
    detic_theta: float = 0.5,
) -> RunResult:
    """
    Methods:
      "Oracle"         : full KG (weight=1.0), all D-steps — upper bound
      "KG-ADAPT+Detic" : empty initial KG, Detic writes weights during U-step
                         execution; recalibrate() upgrades U→D dynamically
      "No-Detic"       : empty initial KG, oracle visibility, adaptive D/U
    """
    from kg_adapt.env.ai2thor_env import AI2THOREnv
    from kg_adapt.agent import KGAdaptAgent

    task = os.path.basename(task_dir)
    use_detic = method == "KG-ADAPT+Detic"

    env = AI2THOREnv(
        file_dir=task_dir,
        scene_id=scene_id,
        use_detic=use_detic,
        detic_score_thresh=0.15,
    )
    try:
        env.reset()

        if method == "Oracle":
            kg = env.get_full_kg()
        else:
            # Start with empty KG — Detic (or oracle visibility) populates it
            # during execution as the robot visits rooms
            kg = env.get_initial_kg()

        relations = _extract_goal_relations(task_dir, scene_id)
        if not relations:
            return RunResult(method=method, task=task, scene_id=scene_id,
                             completed=False, outer_steps=0, rooms_visited=0,
                             n_d_steps=0, n_u_steps=0, n_goals=0, elapsed_s=0.0,
                             error="no goal relations")

        # Initial task graph: Oracle → all D, others → all U (KG empty)
        force_label = "D" if method == "Oracle" else None
        task_graph = _build_task_graph(relations, kg,
                                       force_label=force_label,
                                       detic_theta=detic_theta)

        agent_llm = llm_client if method == "KG-ADAPT+Detic" else None
        allow_downgrade = method != "Oracle"

        agent = KGAdaptAgent(
            schema=_build_schema(),
            kg=kg,
            llm_client=agent_llm,
            llm_model=llm_model if agent_llm else "none",
            max_outer_steps=60,
            max_inner_steps=20,
            allow_d_to_u_downgrade=allow_downgrade,
        )
        agent.annotate_task(task, task_graph)

        route_counts = agent.preview_routes(task_graph)
        n_d = route_counts["direct"]
        n_u = route_counts["search"]

        # Capture Detic weights for goal objects
        detic_weights = {}
        for cid, rel, pid in relations:
            cid_s = str(cid)
            edges = kg.get_edges(cid_s)
            if edges:
                detic_weights[cid_s] = round(max(e.weight for e in edges), 3)

        t0 = time.time()
        result = agent.run(task_graph, env)
        elapsed = round(time.time() - t0, 2)

        return RunResult(
            method=method, task=task, scene_id=scene_id,
            completed=result["completed"],
            outer_steps=result["outer_steps"],
            rooms_visited=env.n_rooms_visited,
            n_d_steps=n_d, n_u_steps=n_u,
            n_goals=len(relations),
            elapsed_s=elapsed,
            detic_weights=detic_weights,
        )

    except Exception as exc:
        logger.exception("run_method %s scene %d: %s", method, scene_id, exc)
        return RunResult(
            method=method, task=task, scene_id=scene_id,
            completed=False, outer_steps=0, rooms_visited=0,
            n_d_steps=0, n_u_steps=0, n_goals=0, elapsed_s=0.0,
            error=str(exc),
        )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

METHODS = ["Oracle", "KG-ADAPT+Detic", "No-Detic"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-llm", action="store_true")
    parser.add_argument("--data-dir", default="data/task")
    parser.add_argument("--tasks", default=None)
    parser.add_argument("--scenes", default=None)
    parser.add_argument("--detic-theta", type=float, default=0.5,
                        help="Detic confidence threshold for D/U routing")
    args = parser.parse_args()

    if args.real_llm:
        from openai import OpenAI
        llm_client = OpenAI(
            api_key="sk-Akxfqns3yu893SxhzeAM4nzM528IcJoI107ZiroMYiaGKb1W",
            base_url="https://toapis.com/v1",
        )
        llm_model = "gpt-5"
        print("Using real LLM: gpt-5 via toapis.com")
    else:
        llm_client = _make_mock_llm()
        llm_model = "mock"
        print("Using mock LLM (semantic room ranking)")

    tasks_scenes = TASKS_SCENES
    if args.tasks:
        allowed = set(args.tasks.split(","))
        tasks_scenes = [(t, s) for t, s in tasks_scenes if t in allowed]
    if args.scenes:
        allowed_s = {int(x) for x in args.scenes.split(",")}
        tasks_scenes = [(t, s) for t, s in tasks_scenes if s in allowed_s]

    all_results: List[RunResult] = []

    for task, scene_id in tasks_scenes:
        task_dir = os.path.join(args.data_dir, task)
        if not os.path.isdir(os.path.join(task_dir, f"scene_{scene_id}")):
            print(f"  [skip] {task} scene {scene_id}")
            continue
        print(f"\n{'='*60}")
        print(f"Task: {task}  Scene: {scene_id}")
        print(f"{'='*60}")

        for method in METHODS:
            print(f"  [{method}] ...", end=" ", flush=True)
            r = run_method(
                task_dir=task_dir,
                scene_id=scene_id,
                method=method,
                llm_client=llm_client,
                llm_model=llm_model,
                detic_theta=args.detic_theta,
            )
            all_results.append(r)
            status = "OK" if r.completed else f"FAIL({r.error[:30]})"
            print(f"{status}  rooms={r.rooms_visited}  D={r.n_d_steps}/U={r.n_u_steps}"
                  f"  t={r.elapsed_s}s")
            if r.detic_weights:
                print(f"    Detic weights: {r.detic_weights}")

    # ---------------------------------------------------------------------------
    # Summary table
    # ---------------------------------------------------------------------------
    if not all_results:
        print("\nNo results.")
        return

    from collections import defaultdict
    agg = defaultdict(lambda: {"sr": [], "rooms": [], "d_ratio": []})
    for r in all_results:
        agg[r.method]["sr"].append(int(r.completed))
        agg[r.method]["rooms"].append(r.rooms_visited)
        total = r.n_d_steps + r.n_u_steps
        agg[r.method]["d_ratio"].append(r.n_d_steps / total if total > 0 else 0.0)

    print(f"\n{'='*65}")
    print(f"{'Method':<20} {'SR%':>6} {'AvgRooms':>10} {'D-ratio':>9} {'N':>4}")
    print(f"{'-'*65}")
    for method in METHODS:
        if method not in agg:
            continue
        d = agg[method]
        n = len(d["sr"])
        sr = 100.0 * sum(d["sr"]) / n
        avg_rooms = sum(d["rooms"]) / n
        avg_d = 100.0 * sum(d["d_ratio"]) / n
        print(f"{method:<20} {sr:>5.1f}% {avg_rooms:>10.2f} {avg_d:>8.1f}% {n:>4}")

    # Per-task breakdown
    print(f"\nPer-task breakdown:")
    task_agg = defaultdict(lambda: defaultdict(lambda: {"sr": [], "rooms": [], "d_ratio": []}))
    for r in all_results:
        total = r.n_d_steps + r.n_u_steps
        task_agg[r.task][r.method]["sr"].append(int(r.completed))
        task_agg[r.task][r.method]["rooms"].append(r.rooms_visited)
        task_agg[r.task][r.method]["d_ratio"].append(
            r.n_d_steps / total if total > 0 else 0.0)

    print(f"\n{'Task':<28} {'Method':<20} {'SR%':>6} {'Rooms':>7} {'D%':>6}")
    print(f"{'-'*70}")
    for task in sorted(task_agg):
        for method in METHODS:
            if method not in task_agg[task]:
                continue
            d = task_agg[task][method]
            n = len(d["sr"])
            sr = 100.0 * sum(d["sr"]) / n
            rooms = sum(d["rooms"]) / n
            dp = 100.0 * sum(d["d_ratio"]) / n
            print(f"{task:<28} {method:<20} {sr:>5.1f}% {rooms:>7.2f} {dp:>5.1f}%")

    # Save raw results
    os.makedirs("data", exist_ok=True)
    out = "data/detic_perception_results.json"
    with open(out, "w") as f:
        json.dump([vars(r) for r in all_results], f, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
