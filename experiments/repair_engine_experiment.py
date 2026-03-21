"""Repair engine experiment: inject wrong KG edges, measure recovery via KGAdaptAgent.

Demonstrates KGRepairEngine role 4 through the actual agent execution loop.

Setup: Object (Apple) is on counter_kitchen. KG has wrong inferred_llm edges
pointing to counter_living and counter_bedroom (both weight < 0.3).

The agent's U-step sees KG edges → tries POMCP inner loop → LookAt/MoveToObject
on wrong receptacle → fails → repair engine removes bad edge → belief resets →
agent retries with remaining KG edges or falls back to room search.

Two conditions × 20 seeds:
  - No-Repair: wrong edges stay; agent exhausts inner steps on wrong locations
  - KG-ADAPT+Repair: repair removes bad edges after each failure; agent converges faster

Metrics: SR, avg outer_steps (proxy for wasted effort)
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from kg_adapt.kg.graph import KGEdge, KGNode, KnowledgeGraph
from kg_adapt.kg.repair_engine import KGRepairEngine, RepairResult
from kg_adapt.env.observation import Observation
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.agent import KGAdaptAgent


OBJ_ID = "apple_1"
TRUE_RECEPTACLE = "counter_kitchen"
WRONG_RECEPTACLES = [("counter_living", 0.25), ("counter_bedroom", 0.20)]
ALL_RECEPTACLES = [TRUE_RECEPTACLE] + [r for r, _ in WRONG_RECEPTACLES]


class MockRepairEnv:
    """Mock env: PickUp/LookAt succeeds only for TRUE_RECEPTACLE."""

    def __init__(self) -> None:
        self.n_attempts = 0
        self._obj_found = False

    def get_current_room_id(self) -> Optional[str]:
        return None

    def get_open_containers(self) -> set:
        return set()

    def get_node_category(self, node_id: str) -> Optional[str]:
        return "Apple" if node_id == OBJ_ID else None

    def execute(self, action: Dict[str, Any], kg: Any = None) -> Observation:
        name = action.get("action", "observe")
        obj = action.get("object", "")

        if name in ("LookAt", "MoveToObject"):
            self.n_attempts += 1
            # Only succeeds if object is at true receptacle
            success = (obj == OBJ_ID and self._obj_found)
            return Observation(success=success, state={})

        if name == "AchieveGoal":
            goal = action.get("goal", "")
            # Succeeds only if goal references true receptacle
            if TRUE_RECEPTACLE in goal:
                self._obj_found = True
                return Observation(
                    success=True,
                    state={"on": [(OBJ_ID, TRUE_RECEPTACLE)]},
                )
            return Observation(success=False, state={})

        if name == "observe":
            return Observation(success=False, state={})

        return Observation(success=False, state={})

    def execute_up_plan(self, plan_actions: List[str],
                        kg: Any = None) -> Observation:
        return Observation(success=False, state={})

    def close(self) -> None:
        pass


class _NoOpRepairEngine(KGRepairEngine):
    def repair(self, failed_action: Dict[str, Any],
               observation: Observation) -> RepairResult:
        return RepairResult(success=True)


def _build_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    for rid in ALL_RECEPTACLES:
        kg.add_node(KGNode(
            id=rid, type="location",
            attributes={"category": "CounterTop", "subtype": "receptacle"},
            certainty=1.0,
        ))
    kg.add_node(KGNode(
        id=OBJ_ID, type="object",
        attributes={"category": "Apple", "subtype": "object"},
        certainty=0.6,
    ))
    # True edge (observed, high weight)
    kg.add_edge(KGEdge(
        src=OBJ_ID, dst=TRUE_RECEPTACLE,
        relation="on", weight=0.15,   # below 0.3 but observed
        source="observed",
    ))
    # Wrong inferred_llm edges (higher weight → agent picks these first)
    for wrong_rec, weight in WRONG_RECEPTACLES:
        kg.add_edge(KGEdge(
            src=OBJ_ID, dst=wrong_rec,
            relation="on", weight=weight,
            source="inferred_llm",
        ))
    return kg


def run_trial(seed: int, use_repair: bool) -> Dict[str, Any]:
    random.seed(seed)
    env = MockRepairEnv()
    kg = _build_kg()

    schema = HumanSchema(
        deterministic_candidates=["on", "in", "near"],
        always_uncertain=[],
        ontology={},
    )
    agent = KGAdaptAgent(
        schema=schema,
        kg=kg,
        llm_client=None,
        max_outer_steps=10,
        max_inner_steps=5,
        camera_coverage=0.9,
        pomcp_simulations=30,
    )
    if not use_repair:
        agent._repair = _NoOpRepairEngine(kg)

    tag = PredicateTag(name="on", certainty=0.0)  # force U-step
    step = TaskStep(
        id="place_apple",
        goal_conditions=[f"on({OBJ_ID},{TRUE_RECEPTACLE})"],
        tag=tag,
    )
    task_graph = TaskGraph(steps=[step])
    result = agent.run(task_graph, env)

    return {
        "success": result["completed"],
        "outer_steps": result["outer_steps"],
        "attempts": env.n_attempts,
    }


def main() -> None:
    n_seeds = 20
    conditions = [("No-Repair", False), ("KG-ADAPT+Repair", True)]

    print("\nRepair Engine Experiment (via KGAdaptAgent)")
    print(f"Object at {TRUE_RECEPTACLE}. Wrong KG edges: {WRONG_RECEPTACLES}")
    print("=" * 65)
    print(f"{'Condition':<22} {'SR%':>5}  {'AvgSteps':>9}  {'AvgAttempts':>12}")
    print("-" * 65)

    stats = {}
    for name, use_repair in conditions:
        results = [run_trial(seed, use_repair) for seed in range(n_seeds)]
        sr = sum(r["success"] for r in results) / n_seeds * 100
        avg_steps = sum(r["outer_steps"] for r in results) / n_seeds
        avg_att = sum(r["attempts"] for r in results) / n_seeds
        stats[name] = {"sr": sr, "steps": avg_steps, "att": avg_att}
        print(f"{name:<22} {sr:>4.0f}%  {avg_steps:>9.2f}  {avg_att:>12.2f}")

    print("=" * 65)
    sr_gain = stats["KG-ADAPT+Repair"]["sr"] - stats["No-Repair"]["sr"]
    att_saved = stats["No-Repair"]["att"] - stats["KG-ADAPT+Repair"]["att"]
    print(f"\nSR gain: {sr_gain:+.0f}%  |  Wasted attempts saved: {att_saved:+.2f}")


if __name__ == "__main__":
    main()
