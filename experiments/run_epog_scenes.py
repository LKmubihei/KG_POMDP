"""Small-sample validation of KG-ADAPT on EPoG scenes.

Usage (run from project root):
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python experiments/run_epog_scenes.py \\
        [--task prepare_breakfast] [--num-scenes 3] [--data-dir data/task]

Prerequisites:
  - models/ symlink: ln -sf epog-main/models models
  - Data generated: see --data-dir

For each EPoG scene the script:
1. Loads ProcEnv via AI2THOREnv.
2. Builds KnowledgeGraph from the full initial state graph.
3. Derives goal relations from start↔goal SceneGraph diff.
4. Runs KGAdaptAgent.run() with real environment and records metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: build TaskGraph from EPoG relations
# ---------------------------------------------------------------------------

def _extract_goal_relations(task_dir: str, scene_id: int) -> List[tuple]:
    """Derive goal relations by diffing start vs goal SceneGraph.

    Returns list of (child_id_int, relation_type_str, parent_id_int).
    """
    from epog.envs.graph import SceneGraph
    scene_sub = os.path.join(task_dir, f"scene_{scene_id}")
    scene_json = os.path.join(scene_sub, f"{scene_id}_scene.json")
    with open(scene_json) as f:
        scene = json.load(f)
    start_g = SceneGraph("start", scene, scene_sub, file_name=f"{scene_id}_start.json")
    goal_g = SceneGraph("goal", scene, scene_sub, file_name=f"{scene_id}_goal.json")
    relations = []
    for child_id, goal_edge in goal_g.edge_dict.items():
        if child_id in start_g.edge_dict:
            if start_g.edge_dict[child_id].parent_id != goal_edge.parent_id:
                relations.append((child_id, goal_edge.relation_type, goal_edge.parent_id))
    return relations


def _build_task_graph(relations: List[tuple], kg: Any, theta: float = 0.8) -> Any:
    """Convert goal-relation tuples into a KG-ADAPT TaskGraph.

    Each relation is (child_id_int, relation_type_str, parent_id_int).

    Certainty assignment:
      - If the child object's CURRENT location is known in the KG
        (any edge from child_id exists), certainty=1.0 → D-step (PDDL).
      - Otherwise certainty=0.0 → U-step (POMCP search).
    This mirrors the paper's intent: D = "we know where to find it and
    how to manipulate it"; U = "location unknown, need to search".
    """
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag

    steps: List[TaskStep] = []
    for i, (child_id_raw, rel_type, parent_id_raw) in enumerate(relations):
        child_id, parent_id = str(child_id_raw), str(parent_id_raw)
        goal_cond = f"{rel_type}({child_id},{parent_id})"

        # D-step if child's current location is in the KG (object is known)
        child_known = bool(kg.get_edges(child_id)) if kg is not None else False
        certainty = 1.0 if child_known else 0.0

        tag = PredicateTag(name=rel_type, certainty=certainty, theta=theta)
        step = TaskStep(
            id=f"step_{i}_{rel_type}_{child_id}_to_{parent_id}",
            goal_conditions=[goal_cond],
            tag=tag,
        )
        steps.append(step)
    return TaskGraph(steps=steps)


# ---------------------------------------------------------------------------
# Helper: build HumanSchema from the "on/in/near" relation vocabulary
# ---------------------------------------------------------------------------

def _build_schema() -> Any:
    from kg_adapt.tagger.human_schema import HumanSchema

    return HumanSchema(
        deterministic_candidates=["on", "in", "near"],
        always_uncertain=[],
        ontology={},
    )


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_scene(task_dir: str, scene_id: int,
              decompose_goal: str | None = None) -> Dict[str, Any]:
    """Run KG-ADAPT on a single scene and return metrics.

    Args:
        task_dir: Path to task data directory.
        scene_id: EPoG scene index.
        decompose_goal: If set, use LLM to decompose this natural-language goal
            instead of building a TaskGraph from EPoG goal relations.
    """
    from kg_adapt.agent import KGAdaptAgent
    from kg_adapt.env.ai2thor_env import AI2THOREnv

    env = AI2THOREnv(file_dir=task_dir, scene_id=scene_id)
    try:
        env.reset()
        kg = env.get_initial_kg()
        logger.info(
            "Scene %d: partial KG — %d nodes (rooms+receptacles), %d edges",
            scene_id, len(kg._nodes), len(kg._edges),
        )
        full_kg = env.get_full_kg()
        logger.info(
            "Scene %d: full KG  — %d nodes, %d edges (oracle reference)",
            scene_id, len(full_kg._nodes), len(full_kg._edges),
        )

        # Extract goal relations by diffing start vs goal SceneGraph
        relations = _extract_goal_relations(task_dir, scene_id)
        if not relations:
            logger.warning("No goal relations found for scene %d", scene_id)
            return {"scene_id": scene_id, "success": False, "outer_steps": 0, "error": "no relations"}
        logger.info("Scene %d: %d goal relations", scene_id, len(relations))

        schema = _build_schema()

        # --- Decide execution path ---
        if decompose_goal:
            # Open-world path: LLM decomposes natural-language goal
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                logger.error("--decompose requires OPENAI_API_KEY to be set")
                return {"scene_id": scene_id, "success": False,
                        "outer_steps": 0, "error": "no OPENAI_API_KEY"}
            from openai import OpenAI
            llm_client = OpenAI(api_key=api_key)
            agent = KGAdaptAgent(
                schema=schema,
                kg=kg,
                max_outer_steps=50,
                max_inner_steps=20,
                llm_client=llm_client,
                llm_model=os.environ.get("OPENAI_MODEL", "gpt-4o"),
            )
            t0 = time.time()
            result = agent.decompose_and_run(decompose_goal, env)
            elapsed = time.time() - t0
            result["mode"] = "decompose"
        else:
            # Classic path: TaskGraph from EPoG goal relations
            task_graph = _build_task_graph(relations, kg)
            n_d = sum(1 for s in task_graph.steps if s.label == "D")
            n_u = sum(1 for s in task_graph.steps if s.label == "U")
            logger.info("Scene %d: %d D-steps (PDDL), %d U-steps (POMCP)", scene_id, n_d, n_u)

            agent = KGAdaptAgent(
                schema=schema,
                kg=kg,
                max_outer_steps=50,
                max_inner_steps=20,
                llm_client=None,
            )
            t0 = time.time()
            result = agent.run(task_graph, env)
            elapsed = time.time() - t0
            result["n_d_steps"] = n_d
            result["n_u_steps"] = n_u
            result["mode"] = "classic"

        result["scene_id"] = scene_id
        result["elapsed_s"] = round(elapsed, 2)
        result["n_nodes_partial"] = len(kg._nodes)
        result["n_nodes_full"] = len(full_kg._nodes)
        result["n_edges_partial"] = len(kg._edges)
        result.setdefault("n_d_steps", "?")
        result.setdefault("n_u_steps", "?")
        logger.info("Scene %d result: %s", scene_id, result)
        return result

    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="KG-ADAPT small-sample evaluation on EPoG scenes")
    parser.add_argument("--task", default="prepare_breakfast")
    parser.add_argument("--num-scenes", type=int, default=3)
    parser.add_argument("--data-dir", default="data/task")
    parser.add_argument(
        "--decompose", metavar="GOAL",
        help="Use LLM to decompose this natural-language goal (requires OPENAI_API_KEY)",
    )
    args = parser.parse_args()

    task_dir = os.path.join(args.data_dir, args.task)

    # Load scene list
    scene_list_path = os.path.join(task_dir, "scene_list.json")
    if not os.path.exists(scene_list_path):
        logger.error(
            "scene_list.json not found at %s — run data generation first:\n"
            "  DISPLAY=:0 PYTHONPATH=src .venv/bin/python -c \"\n"
            "  from epog.data_gen.task_proc_scene import ProcTask\n"
            "  ProcTask().gen_task_by_name('%s', num_scene=%d, save_path='%s')\n"
            "  \"",
            scene_list_path, args.task, args.num_scenes, args.data_dir,
        )
        sys.exit(1)

    with open(scene_list_path) as f:
        scene_ids: List[int] = json.load(f)
    scene_ids = scene_ids[: args.num_scenes]
    logger.info("Evaluating task='%s' on scenes: %s", args.task, scene_ids)

    results = []
    for scene_id in scene_ids:
        try:
            r = run_scene(task_dir, scene_id, decompose_goal=args.decompose)
        except Exception as e:
            logger.exception("Scene %d failed: %s", scene_id, e)
            r = {"scene_id": scene_id, "success": False, "outer_steps": 0, "error": str(e)}
        results.append(r)

    # Print summary table
    mode_label = f"decompose: '{args.decompose}'" if args.decompose else "classic (EPoG relations)"
    print("\n" + "=" * 80)
    print(f"Task: {args.task}  |  Scenes: {len(results)}  |  Mode: {mode_label}")
    print("=" * 80)
    print(f"{'Scene':>8}  {'Success':>8}  {'Steps':>6}  {'D/U':>5}  "
          f"{'KG%':>5}  {'Time(s)':>8}")
    print("-" * 80)
    n_success = 0
    for r in results:
        success = r.get("completed", False)
        n_success += int(success)
        n_partial = r.get("n_nodes_partial", 0)
        n_full = r.get("n_nodes_full", 1)
        kg_pct = round(n_partial / n_full * 100) if n_full else 0
        nd, nu = r.get("n_d_steps", "-"), r.get("n_u_steps", "-")
        print(
            f"{r['scene_id']:>8}  {'✓' if success else '✗':>8}  "
            f"{r.get('outer_steps', '?'):>6}  {nd}/{nu:>3}  "
            f"{kg_pct:>4}%  {r.get('elapsed_s', '?'):>8}"
        )
    print("=" * 80)
    print(f"Success rate: {n_success}/{len(results)} = {n_success/len(results)*100:.1f}%")


if __name__ == "__main__":
    main()
