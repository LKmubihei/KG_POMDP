from __future__ import annotations
import logging
from typing import Any, List, Optional
import unified_planning as up
from unified_planning.shortcuts import OneshotPlanner

logger = logging.getLogger(__name__)

__all__ = ["PDDLPlanner"]


class PDDLPlanner:
    """Wrapper around unified_planning for PDDL planning."""

    def __init__(self, engine: str = "fast-downward") -> None:
        self.engine = engine
        up.shortcuts.get_environment().credits_stream = None

    def solve_step(self, step: Any, kg: Any) -> Optional[List[Any]]:
        """Solve a deterministic task step using unified_planning.

        Builds a minimal UP problem from the TaskStep goal conditions and
        available KG nodes, then calls the configured planner engine.
        Returns list of action strings, or None if unsolvable/error.
        """
        try:
            from unified_planning.shortcuts import (
                UserType, Object, Fluent, InstantaneousAction,
                Problem, BoolType,
            )
            from unified_planning.model import FNode

            # Build a minimal UP problem
            problem = Problem(step.id)
            entity_type = UserType("Entity")

            # Collect object IDs from goal conditions and KG
            obj_ids: List[str] = []
            for cond in step.goal_conditions:
                inner = cond.split("(")[-1].rstrip(")")
                for part in inner.split(","):
                    part = part.strip()
                    if part:
                        obj_ids.append(part)

            if kg is not None:
                for node_id in list(kg._nodes.keys()):
                    if node_id not in obj_ids:
                        obj_ids.append(node_id)

            # Declare objects
            up_objects = {oid: Object(oid, entity_type) for oid in obj_ids}
            for obj in up_objects.values():
                problem.add_object(obj)

            # Declare one fluent per goal predicate
            fluents: dict = {}
            for cond in step.goal_conditions:
                pred = cond.split("(")[0]
                if pred not in fluents:
                    args = cond.split("(")[-1].rstrip(")").split(",")
                    arity = len([a for a in args if a.strip()])
                    params = [entity_type] * arity
                    fluents[pred] = Fluent(pred, BoolType(), **{
                        "x" + str(i): t for i, t in enumerate(params)
                    })
                    problem.add_fluent(fluents[pred], default_initial_value=False)

            # Set initial state from KG edges
            if kg is not None:
                for (src, dst, rel), edge in kg._edges.items():
                    if rel in fluents and src in up_objects and dst in up_objects:
                        problem.set_initial_value(
                            fluents[rel](up_objects[src], up_objects[dst]),
                            edge.weight >= 0.5
                        )

            # Add a no-op action that achieves each goal condition
            for cond in step.goal_conditions:
                pred = cond.split("(")[0]
                args = [a.strip() for a in cond.split("(")[-1].rstrip(")").split(",") if a.strip()]
                if pred in fluents and all(a in up_objects for a in args):
                    act = InstantaneousAction(f"achieve_{cond.replace('(','_').replace(')','').replace(',','_')}")
                    act.add_effect(fluents[pred](*[up_objects[a] for a in args]), True)
                    problem.add_action(act)

            # Set goals
            for cond in step.goal_conditions:
                pred = cond.split("(")[0]
                args = [a.strip() for a in cond.split("(")[-1].rstrip(")").split(",") if a.strip()]
                if pred in fluents and all(a in up_objects for a in args):
                    problem.add_goal(fluents[pred](*[up_objects[a] for a in args]))

            if not problem.goals:
                logger.warning("solve_step: no goals could be encoded for step %s", step.id)
                return None

            with OneshotPlanner(problem_kind=problem.kind) as planner:
                result = planner.solve(problem)
                if result.status in up.engines.results.POSITIVE_OUTCOMES:
                    return [str(a) for a in result.plan.actions]
                logger.warning("solve_step: planner returned %s for step %s", result.status, step.id)
                return None

        except Exception as exc:
            logger.error("solve_step failed for step %s: %s", step.id, exc)
            return None

    def solve_from_pddl(self, domain_path: str,
                         problem_path: str) -> Optional[List[str]]:
        """Solve directly from PDDL files."""
        from unified_planning.io import PDDLReader
        reader = PDDLReader()
        try:
            problem = reader.parse_problem(domain_path, problem_path)
        except Exception as exc:
            logger.error("PDDL parse failed: %s", exc)
            return None

        with OneshotPlanner(name=self.engine,
                             problem_kind=problem.kind) as planner:
            result = planner.solve(problem)
            if result.status in up.engines.results.POSITIVE_OUTCOMES:
                return [str(a) for a in result.plan.actions]
            logger.warning("PDDL solve failed: %s", result.status)
            return None
