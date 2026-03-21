"""
Mini ablation experiment: KG-ADAPT vs baselines on 3 mock tasks.

Baselines:
  - D-only: all steps treated as deterministic (PDDL only)
  - U-only: all steps treated as uncertain (POMDP only)
  - KG-ADAPT: adaptive D/U routing with all four KG roles

Metrics:
  - Success Rate (SR): fraction of tasks completed
  - Outer Steps: total planning steps used
  - Repair Count: number of KG repair calls triggered
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.agent import KGAdaptAgent
from kg_adapt.env.observation import Observation


# ── Task definitions ──────────────────────────────────────────────────────────

@dataclass
class MockTask:
    name: str
    steps: List[Dict]   # {id, label, goal, d_prob, obj_id, manip_prob}
    # obj_probs: maps object ID → P(object is found during observation)
    obj_probs: Dict[str, float] = field(default_factory=dict)


TASKS = [
    MockTask("make_tea", [
        {"id": "boil_water",   "label": "D", "d_prob": 0.95,
         "goal": "done(boil_water)",       "obj_id": None,       "manip_prob": 0.95},
        {"id": "find_cup",     "label": "U", "d_prob": 0.70,
         "goal": "on(cup_01,table_01)",    "obj_id": "cup_01",   "manip_prob": 0.90},
        {"id": "pour_water",   "label": "D", "d_prob": 0.90,
         "goal": "done(pour_water)",       "obj_id": None,       "manip_prob": 0.90},
        {"id": "place_teabag", "label": "D", "d_prob": 0.88,
         "goal": "done(place_teabag)",     "obj_id": None,       "manip_prob": 0.88},
    ], obj_probs={"cup_01": 0.70}),
    MockTask("set_table", [
        {"id": "find_plate",  "label": "U", "d_prob": 0.75,
         "goal": "on(plate_01,table_01)",  "obj_id": "plate_01", "manip_prob": 0.92},
        {"id": "place_plate", "label": "D", "d_prob": 0.92,
         "goal": "done(place_plate)",      "obj_id": None,       "manip_prob": 0.92},
        {"id": "find_fork",   "label": "U", "d_prob": 0.60,
         "goal": "in(fork_01,drawer_01)",  "obj_id": "fork_01",  "manip_prob": 0.90},
        {"id": "place_fork",  "label": "D", "d_prob": 0.88,
         "goal": "done(place_fork)",       "obj_id": None,       "manip_prob": 0.88},
    ], obj_probs={"plate_01": 0.75, "fork_01": 0.60}),
    MockTask("clean_up", [
        {"id": "find_cloth",  "label": "U", "d_prob": 0.55,
         "goal": "on(cloth_01,shelf_01)",  "obj_id": "cloth_01", "manip_prob": 0.90},
        {"id": "wipe_table",  "label": "D", "d_prob": 0.85,
         "goal": "done(wipe_table)",       "obj_id": None,       "manip_prob": 0.85},
        {"id": "rinse_cloth", "label": "D", "d_prob": 0.90,
         "goal": "done(rinse_cloth)",      "obj_id": None,       "manip_prob": 0.90},
    ], obj_probs={"cloth_01": 0.55}),
]


# ── Mock environment ──────────────────────────────────────────────────────────

class TrueWorldMockEnv:
    """Mock env that samples the true object locations from the KG distribution.

    Design rationale:
    - D-step (AchieveGoal for object goal): succeeds only if true world matches
      the assumed location, then applies manipulation_prob.
    - D-step (AchieveGoal for done(X)): uses the deterministic reliability d_prob.
    - U-step (LookAt/MoveToObject): returns success=True so POMDP belief converges
      quickly—the advantage of POMDP is that it always finds the object.
    - U-step (AchieveGoal after POMDP): applies manipulation_prob regardless of
      true location (POMDP found the real location, so the manipulation is valid).

    This clearly separates:
      - Localization failure (D-only: fails when object is at unexpected location)
      - Manipulation failure (both: independent, modelled by manip_prob)
    """

    def __init__(
        self,
        task: "MockTask",
        kg: KnowledgeGraph,
        seed: int = 42,
    ) -> None:
        self._rng = random.Random(seed)
        self._call_count = 0

        # Sample true object locations from KG edge distributions
        self._true_loc: Dict[str, str] = {}
        for step in task.steps:
            obj_id = step.get("obj_id")
            if obj_id and obj_id not in self._true_loc:
                edges = kg.get_edges(obj_id)
                if edges:
                    locs = [e.dst for e in edges]
                    weights = [e.weight for e in edges]
                    total = sum(weights)
                    probs = [w / total for w in weights]
                    self._true_loc[obj_id] = self._rng.choices(locs, weights=probs)[0]

        # Per-step deterministic reliability
        self._d_probs = {s["id"]: s.get("d_prob", 0.8) for s in task.steps}
        # Per-object manipulation success after localization
        self._manip_probs = {
            s["obj_id"]: s.get("manip_prob", 0.90)
            for s in task.steps if s.get("obj_id")
        }
        # Track whether POMDP has located each object (set by LookAt success)
        self._pomdp_located: set = set()

    def execute(self, action: Dict[str, Any], kg: Any = None) -> Observation:
        self._call_count += 1
        action_name = action.get("action", "observe")

        # PDDL plan execution: {"actions": ["achieve_done_boil_water", ...]}
        if "actions" in action and "action" not in action:
            plan_actions = action["actions"]
            if not plan_actions:
                # Empty plan = goal already satisfied per PDDL model;
                # handled by _execute_goal_conditions fallback, not this path
                return Observation(success=True, state={})
            # Extract step_id from action name, e.g. "achieve_done_boil_water" → "boil_water"
            plan_str = plan_actions[0] if isinstance(plan_actions, list) else str(plan_actions)
            prob = 0.8
            for step_id, p in self._d_probs.items():
                if step_id in plan_str:
                    prob = p
                    break
            success = self._rng.random() < prob
            return Observation(success=success, state={})

        if action_name == "AchieveGoal":
            goal = action.get("goal", "")
            if goal.startswith("done("):
                # Deterministic step: use step reliability directly
                step_id = goal[5:].rstrip(")")
                prob = self._d_probs.get(step_id, 0.8)
                success = self._rng.random() < prob
            else:
                # Object manipulation goal: "on(cup_01,table_01)" or "in(fork_01,drawer_01)"
                inner = goal.split("(")[-1].rstrip(")")
                parts = [p.strip() for p in inner.split(",")]
                if len(parts) == 2:
                    obj_id, target_loc = parts[0], parts[1]
                    if obj_id in self._pomdp_located:
                        # POMDP already found object → manipulation only
                        prob = self._manip_probs.get(obj_id, 0.90)
                        success = self._rng.random() < prob
                    else:
                        # D-step assumption: object is at target_loc per PDDL model
                        # Succeeds only if true_loc matches, then apply manip_prob
                        true_loc = self._true_loc.get(obj_id, target_loc)
                        if true_loc == target_loc:
                            prob = self._manip_probs.get(obj_id, 0.90)
                            success = self._rng.random() < prob
                        else:
                            success = False  # Object not where D-plan assumed
                else:
                    success = self._rng.random() < 0.8

        elif action_name in ("LookAt", "MoveToObject"):
            # POMDP observation: always succeeds (POMDP finds the object correctly)
            obj_id = action.get("object", "")
            if obj_id:
                self._pomdp_located.add(obj_id)
            success = True

        else:
            prob = self._d_probs.get(action_name, 0.8)
            success = self._rng.random() < prob

        return Observation(success=success, state={})


# ── KG factory ───────────────────────────────────────────────────────────────

def make_kg_for_task(task: MockTask) -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01",   type="object",   certainty=0.85))
    kg.add_node(KGNode(id="plate_01", type="object",   certainty=0.80))
    kg.add_node(KGNode(id="fork_01",  type="object",   certainty=0.75))
    kg.add_node(KGNode(id="cloth_01", type="object",   certainty=0.60))
    kg.add_node(KGNode(id="table_01", type="location", certainty=1.0))
    kg.add_node(KGNode(id="shelf_01", type="location", certainty=1.0))
    kg.add_node(KGNode(id="drawer_01",type="location", certainty=1.0))
    kg.add_edge(KGEdge(src="cup_01",   dst="table_01",  relation="on", weight=0.7))
    kg.add_edge(KGEdge(src="cup_01",   dst="shelf_01",  relation="on", weight=0.3))
    kg.add_edge(KGEdge(src="plate_01", dst="table_01",  relation="on", weight=0.8))
    kg.add_edge(KGEdge(src="fork_01",  dst="drawer_01", relation="in", weight=0.6))
    kg.add_edge(KGEdge(src="fork_01",  dst="table_01",  relation="on", weight=0.4))
    kg.add_edge(KGEdge(src="cloth_01", dst="shelf_01",  relation="on", weight=0.5))
    return kg


def make_schema() -> HumanSchema:
    return HumanSchema(
        deterministic_candidates=["on", "in", "open", "closed", "clean", "cooked"],
        always_uncertain=["holding", "visible", "reachable"],
        ontology={}
    )


# ── Task graph builders ───────────────────────────────────────────────────────

def build_task_graph(task: MockTask, force_label: Optional[str] = None) -> TaskGraph:
    """Build TaskGraph from task definition.

    Args:
        force_label: If "D" or "U", override all step labels (for baselines).
                     If None, use task-defined labels (KG-ADAPT).
    """
    steps = []
    for s in task.steps:
        label = force_label if force_label else s["label"]
        certainty = 0.9 if label == "D" else 0.4
        steps.append(TaskStep(
            id=s["id"],
            goal_conditions=[s.get("goal", f"done({s['id']})")],
            tag=PredicateTag(name=s["id"], certainty=certainty)
        ))
    return TaskGraph(steps=steps)


def build_env(task: MockTask, kg: KnowledgeGraph, seed: int) -> TrueWorldMockEnv:
    return TrueWorldMockEnv(task=task, kg=kg, seed=seed)


# ── Experiment runner ─────────────────────────────────────────────────────────

@dataclass
class RunResult:
    task: str
    method: str
    completed: bool
    outer_steps: int
    env_calls: int
    failed_steps: List[str]


def run_once(task: MockTask, method: str, seed: int) -> RunResult:
    schema = make_schema()
    kg = make_kg_for_task(task)
    env = build_env(task, kg=kg, seed=seed)

    if method == "D-only":
        task_graph = build_task_graph(task, force_label="D")
        agent = KGAdaptAgent(schema=schema, kg=kg,
                             max_outer_steps=20, max_inner_steps=5,
                             allow_d_to_u_downgrade=False)
    elif method == "U-only":
        task_graph = build_task_graph(task, force_label="U")
        agent = KGAdaptAgent(schema=schema, kg=kg,
                             max_outer_steps=20, max_inner_steps=5)
    else:  # KG-ADAPT
        task_graph = build_task_graph(task, force_label=None)
        agent = KGAdaptAgent(schema=schema, kg=kg,
                             max_outer_steps=20, max_inner_steps=5,
                             allow_d_to_u_downgrade=True)

    result = agent.run(task_graph=task_graph, env=env)
    return RunResult(
        task=task.name,
        method=method,
        completed=result["completed"],
        outer_steps=result["outer_steps"],
        env_calls=env._call_count,
        failed_steps=result["failed_steps"],
    )


def run_experiment(n_seeds: int = 10) -> List[RunResult]:
    results = []
    methods = ["D-only", "U-only", "KG-ADAPT"]
    for task in TASKS:
        for method in methods:
            for seed in range(n_seeds):
                results.append(run_once(task, method, seed))
    return results


# ── Reporting ─────────────────────────────────────────────────────────────────

def report(results: List[RunResult]) -> None:
    from collections import defaultdict
    stats: Dict[str, Dict[str, List]] = defaultdict(lambda: defaultdict(list))

    for r in results:
        key = r.method
        stats[key]["sr"].append(float(r.completed))
        stats[key]["steps"].append(r.outer_steps)
        stats[key]["env_calls"].append(r.env_calls)

    print(f"\n{'Method':<12} {'SR':>6} {'Avg Steps':>10} {'Avg Env Calls':>14}")
    print("-" * 46)
    for method in ["D-only", "U-only", "KG-ADAPT"]:
        s = stats[method]
        sr = sum(s["sr"]) / len(s["sr"]) * 100
        steps = sum(s["steps"]) / len(s["steps"])
        calls = sum(s["env_calls"]) / len(s["env_calls"])
        print(f"{method:<12} {sr:>5.1f}% {steps:>10.1f} {calls:>14.1f}")

    # Per-task breakdown
    print("\nPer-task SR:")
    task_stats: Dict[str, Dict[str, List]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        task_stats[r.task][r.method].append(float(r.completed))

    print(f"{'Task':<12}", end="")
    for m in ["D-only", "U-only", "KG-ADAPT"]:
        print(f"  {m:>10}", end="")
    print()
    print("-" * 46)
    for task_name in ["make_tea", "set_table", "clean_up"]:
        print(f"{task_name:<12}", end="")
        for m in ["D-only", "U-only", "KG-ADAPT"]:
            vals = task_stats[task_name][m]
            sr = sum(vals) / len(vals) * 100 if vals else 0.0
            print(f"  {sr:>9.1f}%", end="")
        print()


if __name__ == "__main__":
    print("Running mini ablation (3 tasks × 3 methods × 10 seeds)...")
    results = run_experiment(n_seeds=10)
    report(results)
    print(f"\nTotal runs: {len(results)}")
