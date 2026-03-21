"""LLM-guided room search vs baseline (no LLM).

Demonstrates the 'KG as Belief Prior' role:
  - Without LLM: rooms visited in arbitrary KG order
  - With LLM: rooms ranked by semantic relevance → fewer rooms searched

Usage:
    # Without real LLM (mock that always picks Kitchen/Bathroom first):
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/llm_prior_comparison.py

    # With real LLM (DeepSeek-compatible OpenAI client):
    DEEPSEEK_API_KEY=sk-... DISPLAY=:0 PYTHONPATH=src:epog-main \\
        .venv/bin/python experiments/llm_prior_comparison.py --real-llm
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("kg_adapt.agent").setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_schema():
    from kg_adapt.tagger.human_schema import HumanSchema
    return HumanSchema(deterministic_candidates=["on", "in", "near"],
                       always_uncertain=[], ontology={})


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
        if cid in start_g.edge_dict and start_g.edge_dict[cid].parent_id != ge.parent_id
    ]


def _build_task_graph(relations, kg):
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag
    steps = []
    for i, (cid, rel, pid) in enumerate(relations):
        cid_s, pid_s = str(cid), str(pid)
        child_known = bool(kg.get_edges(cid_s)) if kg else False
        tag  = PredicateTag(name=rel, certainty=1.0 if child_known else 0.0)
        steps.append(TaskStep(id=f"s{i}_{rel}_{cid_s}_{pid_s}",
                               goal_conditions=[f"{rel}({cid_s},{pid_s})"], tag=tag))
    from kg_adapt.planner.task_graph import TaskGraph
    return TaskGraph(steps=steps)


def _make_mock_llm(semantic_order: Dict[str, List[str]]) -> Any:
    """Create a mock LLM that ranks rooms based on a hand-crafted semantic map.

    semantic_order: {object_category: [room_type_ranked...]}
    """
    mock = MagicMock()

    def _create(**kwargs):
        content = kwargs["messages"][0]["content"]
        # Extract object category from prompt
        obj_cat = "unknown"
        for line in content.split("\n"):
            if "find a " in line:
                obj_cat = line.split("'")[1]
                break
        # Get semantic ranking for this object
        ranked = semantic_order.get(obj_cat, [])
        resp = MagicMock()
        resp.choices[0].message.content = json.dumps(ranked)
        return resp

    mock.chat.completions.create.side_effect = _create
    return mock


def _run_one(task: str, scene_id: int, llm_client: Optional[Any],
             llm_label: str, data_dir: str = "data/task") -> Dict[str, Any]:
    from kg_adapt.env.ai2thor_env import AI2THOREnv
    from kg_adapt.agent import KGAdaptAgent

    task_dir = os.path.join(data_dir, task)
    env = AI2THOREnv(file_dir=task_dir, scene_id=scene_id)
    env.reset()
    kg = env.get_initial_kg()

    relations = _extract_goal_relations(task_dir, scene_id)
    task_graph = _build_task_graph(relations, kg)
    n_u = sum(1 for s in task_graph.steps if s.label == "U")

    agent = KGAdaptAgent(schema=_build_schema(), kg=kg,
                         llm_client=llm_client,
                         llm_model="deepseek-chat" if llm_client else "none",
                         max_outer_steps=50, max_inner_steps=20)

    t0 = time.time()
    result = agent.run(task_graph, env)
    elapsed = round(time.time() - t0, 2)

    metrics = {
        "llm": llm_label,
        "task": task,
        "scene_id": scene_id,
        "completed": result["completed"],
        "n_u_steps": n_u,
        "rooms_visited": env.n_rooms_visited,
        "elapsed_s": elapsed,
    }
    env.close()
    return metrics


# ---------------------------------------------------------------------------
# Semantic priors for mock LLM  (ground-truth room orderings per EPoG tasks)
# ---------------------------------------------------------------------------

# These reflect real-world semantics: Kitchen is where food items live,
# Livingroom has sofa/remote, Bedroom has alarm clock etc.
SEMANTIC_ORDER = {
    # prepare_breakfast objects
    "Apple":  ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Bread":  ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Fork":   ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Plate":  ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    # working_in_bedroom objects
    "AlarmClock": ["Bedroom", "Kitchen", "LivingRoom", "Bathroom"],
    "CD":         ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "Laptop":     ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "Pencil":     ["Bedroom", "Kitchen", "LivingRoom", "Bathroom"],
    # movie_and_snack_night objects
    "RemoteControl": ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    # make_tea_and_relax objects
    "Kettle": ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Cup":    ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    # prepare_bath objects
    "SoapBottle": ["Bathroom", "Kitchen", "Bedroom", "LivingRoom"],
    "Cloth":      ["Bathroom", "Bedroom", "Kitchen", "LivingRoom"],
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-llm", action="store_true",
                        help="Use real DeepSeek API (DEEPSEEK_API_KEY env var required)")
    parser.add_argument("--data-dir", default="data/task")
    args = parser.parse_args()

    if args.real_llm:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            sys.exit("DEEPSEEK_API_KEY not set")
        from openai import OpenAI
        real_client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"))
        llm_variants = [
            (None,        "No LLM  (baseline)"),
            (real_client, "DeepSeek (real)  "),
        ]
    else:
        mock_client = _make_mock_llm(SEMANTIC_ORDER)
        llm_variants = [
            (None,        "No LLM  (baseline)"),
            (mock_client, "Mock LLM (semantic)"),
        ]

    # Evaluate on all 5 tasks, scene 0 from each
    tasks_scenes = [
        ("prepare_breakfast",    4),
        ("working_in_bedroom",   377),
        ("movie_and_snack_night",69),
        ("make_tea_and_relax",   3),
        ("prepare_bath",         69),
    ]

    all_results: Dict[str, List[Dict]] = {label: [] for _, label in llm_variants}

    for task, scene_id in tasks_scenes:
        for llm_client, label in llm_variants:
            m = _run_one(task, scene_id, llm_client, label, args.data_dir)
            all_results[label].append(m)
            print(f"  {label} | {task:25s} scene {scene_id} | "
                  f"rooms={m['rooms_visited']} done={'✓' if m['completed'] else '✗'}")

    # Summary table
    print("\n" + "=" * 72)
    print("  KG as Belief Prior: LLM-guided room search vs baseline")
    print("=" * 72)
    print(f"{'Task':<28} {'Scene':>6}  {'No LLM':>8}  {'LLM':>8}  {'Saved':>7}")
    print(f"{'':28} {'':6}  {'rooms':>8}  {'rooms':>8}  {'rooms':>7}")
    print("-" * 72)

    labels = [label for _, label in llm_variants]
    baseline_results = all_results[labels[0]]
    llm_results      = all_results[labels[1]]

    total_base, total_llm = 0, 0
    for b, l in zip(baseline_results, llm_results):
        saved = b["rooms_visited"] - l["rooms_visited"]
        total_base += b["rooms_visited"]
        total_llm  += l["rooms_visited"]
        print(f"{b['task']:<28} {b['scene_id']:>6}  "
              f"{b['rooms_visited']:>8}  {l['rooms_visited']:>8}  "
              f"{saved:>+7}")

    print("-" * 72)
    print(f"{'Total':>35}  {total_base:>8}  {total_llm:>8}  "
          f"{total_base - total_llm:>+7}")
    print("=" * 72)


if __name__ == "__main__":
    main()
