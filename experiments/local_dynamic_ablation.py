"""Targeted local-search ablation: dynamic local POMDP vs heuristic local search.

This experiment isolates the local-search contribution under persistent memory.
Protocol:
  1. Run task 1 (prepare_breakfast) to build a persistent KG in a scene.
  2. Reset the scene to task 2 (movie_and_snack_night) but keep the KG.
  3. Compare two local backends when stale / ambiguous remembered locations occur:
       - DynamicLocal   : online compiled local POMDP
       - HeuristicLocal : static ranked anchor search

The room-discovery loop remains the same; only the local residual search module changes.
This makes the comparison targeted rather than conflating local and global search.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

TASK_1 = "prepare_breakfast"
TASK_2 = "movie_and_snack_night"
METHODS = ["DynamicLocal", "HeuristicLocal"]


def _extract_goal_relations(task_dir: str, scene_id: int) -> List[tuple]:
    from epog.envs.graph import SceneGraph

    scene_sub = os.path.join(task_dir, f"scene_{scene_id}")
    with open(os.path.join(scene_sub, f"{scene_id}_scene.json")) as f:
        scene = json.load(f)
    start_g = SceneGraph("start", scene, scene_sub, file_name=f"{scene_id}_start.json")
    goal_g = SceneGraph("goal", scene, scene_sub, file_name=f"{scene_id}_goal.json")
    return [
        (cid, ge.relation_type, ge.parent_id)
        for cid, ge in goal_g.edge_dict.items()
        if cid in start_g.edge_dict and start_g.edge_dict[cid].parent_id != ge.parent_id
    ]


def _build_task_graph(relations: List[tuple], kg: Any) -> Any:
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag

    steps = []
    for i, (cid, rel, pid) in enumerate(relations):
        cid_s, pid_s = str(cid), str(pid)
        certainty = 1.0 if kg.get_edges(cid_s) else 0.0
        steps.append(
            TaskStep(
                id=f"s{i}_{rel}_{cid_s}_{pid_s}",
                goal_conditions=[f"{rel}({cid_s},{pid_s})"],
                tag=PredicateTag(name=rel, certainty=certainty),
                route_policy="auto",
            )
        )
    return TaskGraph(steps=steps)


def _build_schema():
    from kg_adapt.tagger.human_schema import HumanSchema

    return HumanSchema(
        deterministic_candidates=["on", "in", "near"],
        always_uncertain=[],
        ontology={},
    )


@dataclass
class AblationResult:
    method: str
    scene_id: int
    seed: int
    build_success: bool
    eval_success: bool
    build_rooms: int
    eval_rooms: int
    eval_distance_m: float
    eval_elapsed_s: float
    n_direct_steps: int
    n_search_steps: int
    local_search_calls: int
    local_search_successes: int
    local_search_actions: int
    local_search_recompiles: int
    direct_recovery_successes: int
    route_reasons: Dict[str, int]


def _set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass


def run_method(
    scene_id: int,
    seed: int,
    data_dir: str,
    method: str,
    use_detic: bool,
    detic_score_thresh: float,
) -> AblationResult:
    from kg_adapt.agent import KGAdaptAgent
    from kg_adapt.env.ai2thor_env import AI2THOREnv

    _set_seed(seed)
    task1_dir = os.path.join(data_dir, TASK_1)
    task2_dir = os.path.join(data_dir, TASK_2)
    env = AI2THOREnv(
        file_dir=task1_dir,
        scene_id=scene_id,
        use_detic=use_detic,
        detic_score_thresh=detic_score_thresh,
    )
    try:
        env.reset()
        kg = env.get_initial_kg()
        schema = _build_schema()
        local_search_mode = "dynamic" if method == "DynamicLocal" else "heuristic"

        build_agent = KGAdaptAgent(
            schema=schema,
            kg=kg,
            max_outer_steps=60,
            max_inner_steps=20,
            local_search_mode=local_search_mode,
        )
        build_graph = _build_task_graph(_extract_goal_relations(task1_dir, scene_id), kg)
        build_agent.preview_routes(build_graph)
        build_result = build_agent.run(build_graph, env)
        build_rooms = env.n_rooms_visited

        env.file_dir = task2_dir
        env.reset()
        env.n_rooms_visited = 0

        eval_agent = KGAdaptAgent(
            schema=schema,
            kg=kg,
            max_outer_steps=60,
            max_inner_steps=20,
            local_search_mode=local_search_mode,
        )
        eval_graph = _build_task_graph(_extract_goal_relations(task2_dir, scene_id), kg)
        route_counts = eval_agent.preview_routes(eval_graph)
        t0 = time.time()
        eval_result = eval_agent.run(eval_graph, env)
        elapsed = round(time.time() - t0, 2)

        return AblationResult(
            method=method,
            scene_id=scene_id,
            seed=seed,
            build_success=build_result["completed"],
            eval_success=eval_result["completed"],
            build_rooms=build_rooms,
            eval_rooms=env.n_rooms_visited,
            eval_distance_m=round(env.get_total_distance(), 2),
            eval_elapsed_s=elapsed,
            n_direct_steps=eval_result.get("n_direct_steps", route_counts["direct"]),
            n_search_steps=eval_result.get("n_search_steps", route_counts["search"]),
            local_search_calls=eval_result.get("local_search_calls", 0),
            local_search_successes=eval_result.get("local_search_successes", 0),
            local_search_actions=eval_result.get("local_search_actions", 0),
            local_search_recompiles=eval_result.get("local_search_recompiles", 0),
            direct_recovery_successes=eval_result.get("direct_recovery_successes", 0),
            route_reasons=eval_result.get("route_reasons", {}),
        )
    finally:
        env.close()


def _print_results(results: List[AblationResult]) -> None:
    print(f"\n{'='*118}")
    print("  Local Search Ablation | Persistent-KG | task2 only")
    print(f"{'='*118}")
    print(
        f"{'Method':<16} {'Scene':>5} {'Seed':>4} {'EvalOK':>7} {'EvalRooms':>10} "
        f"{'Dist(m)':>10} {'D/U':>7} {'LocalCalls':>11} {'LocalActs':>10} "
        f"{'Recompile':>10} {'Recoveries':>10} {'Time(s)':>8}"
    )
    print("-" * 118)
    for r in results:
        done = "✓" if r.eval_success else "✗"
        print(
            f"{r.method:<16} {r.scene_id:>5} {r.seed:>4} {done:>7} {r.eval_rooms:>10} "
            f"{r.eval_distance_m:>10.1f} {r.n_direct_steps:>2}/{r.n_search_steps:<4} "
            f"{r.local_search_calls:>11} {r.local_search_actions:>10} "
            f"{r.local_search_recompiles:>10} {r.direct_recovery_successes:>10} "
            f"{r.eval_elapsed_s:>8.2f}"
        )
    print("=" * 118)

    agg = defaultdict(list)
    for r in results:
        agg[r.method].append(r)
    print("\nAggregated:")
    for method, rows in agg.items():
        n = len(rows)
        print(
            f"  {method:<16} "
            f"EvalSR={sum(1 for r in rows if r.eval_success)/n:.3f} "
            f"AvgRooms={sum(r.eval_rooms for r in rows)/n:.2f} "
            f"AvgDist={sum(r.eval_distance_m for r in rows)/n:.2f} "
            f"AvgLocalActs={sum(r.local_search_actions for r in rows)/n:.2f} "
            f"AvgRecompiles={sum(r.local_search_recompiles for r in rows)/n:.2f} "
            f"Recoveries={sum(r.direct_recovery_successes for r in rows)/n:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dynamic local POMDP vs heuristic local search ablation"
    )
    parser.add_argument("--data-dir", default="data/task")
    parser.add_argument("--scenes", default="69,134")
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--use-detic", action="store_true")
    parser.add_argument("--detic-score-thresh", type=float, default=0.15)
    args = parser.parse_args()

    scene_ids = [int(x.strip()) for x in args.scenes.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    results: List[AblationResult] = []
    for method in METHODS:
        for scene_id in scene_ids:
            for seed in seeds:
                logger.info(
                    "=== Local ablation: method=%s scene=%d seed=%d detic=%s ===",
                    method, scene_id, seed, args.use_detic,
                )
                results.append(
                    run_method(
                        scene_id=scene_id,
                        seed=seed,
                        data_dir=args.data_dir,
                        method=method,
                        use_detic=args.use_detic,
                        detic_score_thresh=args.detic_score_thresh,
                    )
                )

    _print_results(results)


if __name__ == "__main__":
    main()
