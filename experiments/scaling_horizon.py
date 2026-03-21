"""Scaling Horizon Experiment: performance vs task length.

Generates tasks of increasing length (n_steps = 5, 10, 15, 20, 25) from
a single EPoG scene by programmatically selecting n_steps pickable objects
and assigning each a new goal receptacle.

Compares four methods across multiple seeds and task lengths:
  - Oracle       : full KG (all locations known) → only D-steps, no room search
  - KG-ADAPT     : partial KG + adaptive D/U + LLM-ranked room search (ours)
  - No-LLM       : partial KG + adaptive D/U + random room order (ablation)
  - Partial-PDDL : partial KG + all D-steps → degrades to direct execution

Plots (if matplotlib available):
  - rooms_visited vs n_steps  (main result)
  - outer_steps   vs n_steps
  - success_rate  vs n_steps

Usage:
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/scaling_horizon.py \\
        [--task prepare_breakfast] [--scene-id 4] \\
        [--n-steps 5,10,15,20,25] [--n-seeds 3]

    # With real LLM:
    DEEPSEEK_API_KEY=sk-... DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/scaling_horizon.py --real-llm
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

METHODS = ["Oracle", "KG-ADAPT", "No-LLM", "Partial-PDDL"]

# ---------------------------------------------------------------------------
# LLM helpers (reused from llm_prior_comparison)
# ---------------------------------------------------------------------------

SEMANTIC_ORDER: Dict[str, List[str]] = {
    "Apple":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Bread":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Fork":         ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Plate":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Knife":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Bowl":         ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Egg":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Lettuce":      ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Potato":       ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Tomato":       ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Pot":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Cup":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Mug":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Bottle":       ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "SaltShaker":   ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "PepperShaker": ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "SoapBottle":   ["Bathroom", "Kitchen", "Bedroom", "LivingRoom"],
    "Plunger":      ["Bathroom", "Kitchen", "Bedroom", "LivingRoom"],
    "ToiletPaper":  ["Bathroom", "Bedroom", "Kitchen", "LivingRoom"],
    "SprayBottle":  ["Bathroom", "Kitchen", "Bedroom", "LivingRoom"],
    "AlarmClock":   ["Bedroom", "Kitchen", "LivingRoom", "Bathroom"],
    "Book":         ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "Laptop":       ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "Pen":          ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "KeyChain":     ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "CellPhone":    ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "Watch":        ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "RemoteControl":["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "Vase":         ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "Statue":       ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "TissueBox":    ["Bedroom", "Bathroom", "LivingRoom", "Kitchen"],
    "CD":           ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "BasketBall":   ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "BaseballBat":  ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "Box":          ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "Pillow":       ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "DeskLamp":     ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "GarbageBag":   ["Kitchen", "Bathroom", "LivingRoom", "Bedroom"],
    "GarbageCan":   ["Kitchen", "Bathroom", "LivingRoom", "Bedroom"],
    "HousePlant":   ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "CreditCard":   ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
}


def _make_semantic_mock_llm() -> Any:
    mock = MagicMock()

    def _create(**kwargs):
        content = ""
        msgs = kwargs.get("messages", [])
        if msgs:
            content = msgs[-1].get("content", "")
        if "Rank these rooms" in content or "rank" in content.lower():
            obj_cat = "unknown"
            for line in content.split("\n"):
                if "'" in line and ("find" in line.lower() or "robot" in line.lower()):
                    parts = line.split("'")
                    if len(parts) >= 2:
                        obj_cat = parts[1]
                        break
            ranked = SEMANTIC_ORDER.get(obj_cat, [])
            available: List[str] = []
            try:
                after = content.split("Available rooms:")[1].split("\n")[0].strip()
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
        resp = MagicMock()
        resp.choices[0].message.content = "[]"
        return resp

    mock.chat.completions.create.side_effect = _create
    return mock


# ---------------------------------------------------------------------------
# Task generator
# ---------------------------------------------------------------------------

@dataclass
class GeneratedTask:
    """A programmatically generated multi-step rearrangement task."""
    scene_id: int
    n_steps: int
    seed: int
    # list of (child_id_int, relation, parent_id_int)
    goals: List[Tuple[int, str, int]] = field(default_factory=list)


def _get_pickable_objects(state_graph: Any) -> List[Tuple[int, str, int]]:
    """Return list of (node_id, category, current_parent_id) for pickable objects.

    Pickable = kinematic=False in semantic_info (AI2THOR small objects)
               AND current parent is a receptacle (not a room).
    Objects directly in rooms (e.g. GarbageBag, DogBed) are excluded because
    they cannot be picked up via the Walk→Pick action sequence.
    Excludes virtual nodes and rooms.
    """
    pickable = []
    for nid, node in state_graph.node_dict.items():
        if node.is_virtual() or node.is_room():
            continue
        si = node.semantic_info or {}
        if si.get("kinematic", True):
            continue  # fixed furniture
        if nid not in state_graph.edge_dict:
            continue  # no parent edge (root object)
        parent_id = state_graph.edge_dict[nid].parent_id
        parent_node = state_graph.node_dict.get(parent_id)
        # Skip objects whose immediate parent is a room (unpickable)
        if parent_node is not None and parent_node.is_room():
            continue
        pickable.append((nid, node.category, parent_id))
    return pickable


def _get_receptacles(state_graph: Any) -> List[Tuple[int, str, int]]:
    """Return list of (node_id, category, room_id) for receptacles.

    Receptacles = kinematic=True, non-room nodes with an edge to a room.
    """
    # Find which room each node belongs to (walk up edge chain)
    def find_room(nid: int, depth: int = 0) -> Optional[int]:
        if depth > 5:
            return None
        node = state_graph.node_dict.get(nid)
        if node is None:
            return None
        if node.is_room():
            return nid
        edge = state_graph.edge_dict.get(nid)
        if edge is None:
            return None
        return find_room(edge.parent_id, depth + 1)

    receptacles = []
    for nid, node in state_graph.node_dict.items():
        if node.is_virtual() or node.is_room():
            continue
        si = node.semantic_info or {}
        if not si.get("kinematic", True):
            continue  # not fixed → it's a pickable object, not a receptacle
        room_id = find_room(nid)
        if room_id is None:
            continue
        receptacles.append((nid, node.category, room_id))
    return receptacles


def generate_task(env: Any, n_steps: int, seed: int) -> Optional[GeneratedTask]:
    """Generate a rearrangement task by randomly selecting n_steps pickable objects.

    Each object is assigned a goal receptacle in a DIFFERENT room than its
    current location, ensuring the robot must navigate between rooms.

    Returns None if the scene doesn't have enough objects.
    """
    rng = random.Random(seed)
    sg = env._proc_env.state_graph

    pickable = _get_pickable_objects(sg)
    receptacles = _get_receptacles(sg)

    # Build room-to-receptacles map
    room_to_receps: Dict[int, List[Tuple[int, str, int]]] = {}
    for rid, cat, room_id in receptacles:
        room_to_receps.setdefault(room_id, []).append((rid, cat, room_id))

    all_rooms = list(room_to_receps.keys())
    if len(all_rooms) < 2:
        logger.warning("generate_task: fewer than 2 rooms in scene")
        return None

    if len(pickable) < n_steps:
        logger.warning(
            "generate_task: only %d pickable objects, cannot generate %d steps",
            len(pickable), n_steps,
        )
        n_steps = len(pickable)

    rng.shuffle(pickable)
    selected = pickable[:n_steps]

    goals: List[Tuple[int, str, int]] = []
    for obj_id, obj_cat, current_parent_id in selected:
        # Find current room
        current_parent = sg.node_dict.get(current_parent_id)
        current_room = None
        if current_parent is not None:
            for rid, cat, room_id in receptacles:
                if rid == current_parent_id:
                    current_room = room_id
                    break

        # Pick a target receptacle in a different room
        other_rooms = [r for r in all_rooms if r != current_room]
        if not other_rooms:
            other_rooms = all_rooms  # fallback

        target_room = rng.choice(other_rooms)
        candidates = room_to_receps[target_room]
        target_recep_id, _, _ = rng.choice(candidates)

        goals.append((obj_id, "on", target_recep_id))

    return GeneratedTask(
        scene_id=env.scene_id,
        n_steps=len(goals),
        seed=seed,
        goals=goals,
    )


def task_to_task_graph(task: GeneratedTask, kg: Any,
                       force_label: Optional[str] = None) -> Any:
    """Convert GeneratedTask to a TaskGraph for the agent.

    force_label: 'D' → all deterministic; None → adaptive (D if child in KG).
    """
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag

    steps = []
    for i, (child_id, rel, parent_id) in enumerate(task.goals):
        cid_s, pid_s = str(child_id), str(parent_id)
        if force_label == "D":
            certainty = 1.0
        else:
            child_known = bool(kg.get_edges(cid_s)) if kg is not None else False
            certainty = 1.0 if child_known else 0.0
        tag = PredicateTag(name=rel, certainty=certainty)
        steps.append(TaskStep(
            id=f"s{i}_{rel}_{cid_s}_{pid_s}",
            goal_conditions=[f"{rel}({cid_s},{pid_s})"],
            tag=tag,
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
# Single-run executor
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    method: str
    n_steps: int
    seed: int
    scene_id: int
    completed: bool
    outer_steps: int
    rooms_visited: int
    n_d_steps: int
    n_u_steps: int
    elapsed_s: float
    error: str = ""


def run_one(task_dir: str, scene_id: int, n_steps: int, seed: int,
            method: str, llm_client: Optional[Any] = None) -> RunResult:
    """Run method on one generated task. Resets env each call."""
    from kg_adapt.env.ai2thor_env import AI2THOREnv
    from kg_adapt.agent import KGAdaptAgent

    env = AI2THOREnv(file_dir=task_dir, scene_id=scene_id)
    try:
        env.reset()

        # Generate task from live scene
        gen_task = generate_task(env, n_steps=n_steps, seed=seed)
        if gen_task is None or not gen_task.goals:
            return RunResult(method=method, n_steps=n_steps, seed=seed,
                             scene_id=scene_id, completed=False, outer_steps=0,
                             rooms_visited=0, n_d_steps=0, n_u_steps=0,
                             elapsed_s=0.0, error="task generation failed")

        actual_n = gen_task.n_steps  # may be < requested if not enough objects

        # Choose KG richness and task-graph labeling
        if method == "Oracle":
            kg = env.get_full_kg()
            tg = task_to_task_graph(gen_task, kg, force_label=None)  # D for known
            agent_llm = llm_client
        elif method == "KG-ADAPT":
            kg = env.get_initial_kg()
            tg = task_to_task_graph(gen_task, kg, force_label=None)  # U for unknown
            agent_llm = llm_client
        elif method == "No-LLM":
            kg = env.get_initial_kg()
            tg = task_to_task_graph(gen_task, kg, force_label=None)
            agent_llm = None
        elif method == "Partial-PDDL":
            kg = env.get_initial_kg()
            tg = task_to_task_graph(gen_task, kg, force_label="D")  # all D
            agent_llm = None
        else:
            raise ValueError(f"Unknown method: {method}")

        n_d = sum(1 for s in tg.steps if s.label == "D")
        n_u = sum(1 for s in tg.steps if s.label == "U")

        agent = KGAdaptAgent(
            schema=_build_schema(),
            kg=kg,
            llm_client=agent_llm,
            llm_model="deepseek-chat" if agent_llm else "none",
            max_outer_steps=actual_n * 4,   # generous budget per step
            max_inner_steps=20,
        )

        t0 = time.time()
        result = agent.run(tg, env)
        elapsed = round(time.time() - t0, 2)

        return RunResult(
            method=method, n_steps=actual_n, seed=seed, scene_id=scene_id,
            completed=result["completed"],
            outer_steps=result["outer_steps"],
            rooms_visited=env.n_rooms_visited,
            n_d_steps=n_d, n_u_steps=n_u,
            elapsed_s=elapsed,
        )

    except Exception as exc:
        logger.exception("run_one %s n=%d seed=%d failed: %s", method, n_steps, seed, exc)
        return RunResult(method=method, n_steps=n_steps, seed=seed,
                         scene_id=scene_id, completed=False, outer_steps=0,
                         rooms_visited=0, n_d_steps=0, n_u_steps=0,
                         elapsed_s=0.0, error=str(exc)[:80])
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _aggregate(results: List[RunResult]) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Aggregate results into {method: {n_steps: {metric: mean}}}."""
    from collections import defaultdict
    raw: Dict[str, Dict[int, Dict[str, list]]] = {}
    for r in results:
        raw.setdefault(r.method, {}).setdefault(r.n_steps, {})
        d = raw[r.method][r.n_steps]
        d.setdefault("completed", []).append(float(r.completed))
        d.setdefault("outer_steps", []).append(r.outer_steps)
        d.setdefault("rooms_visited", []).append(r.rooms_visited)
        d.setdefault("elapsed_s", []).append(r.elapsed_s)

    agg: Dict[str, Dict[int, Dict[str, float]]] = {}
    for method, by_n in raw.items():
        agg[method] = {}
        for n, metrics in by_n.items():
            agg[method][n] = {k: sum(v) / len(v) for k, v in metrics.items()}
    return agg


def print_results(results: List[RunResult], n_steps_list: List[int]) -> None:
    agg = _aggregate(results)

    for metric, label in [
        ("rooms_visited", "Avg Rooms Visited"),
        ("outer_steps",   "Avg Outer Steps"),
        ("completed",     "Success Rate"),
    ]:
        print(f"\n{'='*70}")
        print(f"  {label}")
        print(f"{'='*70}")
        header = f"{'Method':<16}" + "".join(f"  n={n:>2}" for n in n_steps_list)
        print(header)
        print("-" * len(header))
        for method in METHODS:
            if method not in agg:
                continue
            row = f"{method:<16}"
            for n in n_steps_list:
                val = agg[method].get(n, {}).get(metric)
                if val is None:
                    row += "     —"
                elif metric == "completed":
                    row += f"  {val*100:>4.0f}%"
                else:
                    row += f"  {val:>5.1f}"
            print(row)

    # Key finding: KG-ADAPT vs No-LLM rooms saved
    if "KG-ADAPT" in agg and "No-LLM" in agg:
        print(f"\n  Rooms saved by LLM ranking (KG-ADAPT vs No-LLM):")
        for n in n_steps_list:
            kg = agg["KG-ADAPT"].get(n, {}).get("rooms_visited")
            nollm = agg["No-LLM"].get(n, {}).get("rooms_visited")
            if kg is not None and nollm is not None:
                print(f"    n={n:>2}: {nollm:.1f} → {kg:.1f}  (saved {nollm-kg:+.1f})")


def save_results_json(results: List[RunResult], path: str) -> None:
    import dataclasses
    data = [dataclasses.asdict(r) for r in results]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to: {path}")


def plot_results(results: List[RunResult], n_steps_list: List[int],
                 output_path: str = "temp/scaling_horizon.png") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plot")
        return

    agg = _aggregate(results)
    colors = {"Oracle": "#2196F3", "KG-ADAPT": "#4CAF50",
              "No-LLM": "#FF9800", "Partial-PDDL": "#F44336"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics = [
        ("rooms_visited", "Avg Rooms Visited", axes[0]),
        ("outer_steps",   "Avg Outer Steps",   axes[1]),
        ("completed",     "Success Rate",       axes[2]),
    ]

    for metric, ylabel, ax in metrics:
        for method in METHODS:
            if method not in agg:
                continue
            xs = sorted(n for n in n_steps_list if n in agg[method])
            ys = [agg[method][n].get(metric, 0) for n in xs]
            if metric == "completed":
                ys = [y * 100 for y in ys]
            ax.plot(xs, ys, "o-", label=method,
                    color=colors.get(method, "gray"), linewidth=2, markersize=6)
        ax.set_xlabel("Task Length (# steps)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend(fontsize=8)
        ax.set_xticks(n_steps_list)
        ax.grid(True, alpha=0.3)

    fig.suptitle("KG-ADAPT: Performance vs Task Length", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scaling horizon: KG-ADAPT vs baselines across task lengths"
    )
    parser.add_argument("--task", default="prepare_breakfast")
    parser.add_argument("--scene-id", type=int, default=4)
    parser.add_argument("--n-steps", default="5,10,15,20,25",
                        help="Comma-separated list of task lengths to evaluate")
    parser.add_argument("--n-seeds", type=int, default=3,
                        help="Number of random seeds per (method, n_steps) pair")
    parser.add_argument("--data-dir", default="data/task")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--real-llm", action="store_true")
    parser.add_argument("--output-json", default="temp/scaling_results.json")
    parser.add_argument("--output-plot", default="temp/scaling_horizon.png")
    args = parser.parse_args()

    n_steps_list = [int(s.strip()) for s in args.n_steps.split(",")]
    methods = [m.strip() for m in args.methods.split(",")]
    task_dir = os.path.join(args.data_dir, args.task)

    if not os.path.isdir(task_dir):
        print(f"ERROR: {task_dir} not found", file=sys.stderr)
        sys.exit(1)

    # LLM client
    if args.real_llm:
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            sys.exit("DEEPSEEK_API_KEY or OPENAI_API_KEY required for --real-llm")
        from openai import OpenAI
        base_url = "https://api.deepseek.com/v1" if os.environ.get("DEEPSEEK_API_KEY") else None
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        llm_client = OpenAI(**kwargs)
        llm_label = "Real LLM"
    else:
        llm_client = _make_semantic_mock_llm()
        llm_label = "Mock semantic LLM"

    total_runs = len(n_steps_list) * len(methods) * args.n_seeds
    print(f"\nScaling Horizon Experiment")
    print(f"  Task:       {args.task}  (scene {args.scene_id})")
    print(f"  n_steps:    {n_steps_list}")
    print(f"  Methods:    {methods}")
    print(f"  Seeds:      {args.n_seeds}  (per cell)")
    print(f"  Total runs: {total_runs}")
    print(f"  LLM:        {llm_label}")
    print()

    all_results: List[RunResult] = []
    run_idx = 0
    for n in n_steps_list:
        for method in methods:
            for seed in range(args.n_seeds):
                run_idx += 1
                print(f"  [{run_idx:>3}/{total_runs}]  {method:<16} n={n:>2}  seed={seed}  ... ",
                      end="", flush=True)
                r = run_one(task_dir, args.scene_id, n, seed, method, llm_client)
                status = "✓" if r.completed else (f"✗ {r.error[:25]}" if r.error else "✗")
                print(f"{status}  rooms={r.rooms_visited}  steps={r.outer_steps}  "
                      f"time={r.elapsed_s}s")
                all_results.append(r)

    print_results(all_results, n_steps_list)
    save_results_json(all_results, args.output_json)
    plot_results(all_results, n_steps_list, args.output_plot)


if __name__ == "__main__":
    main()
