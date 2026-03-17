from __future__ import annotations
import logging
from typing import Any, List, Optional, Set
import unified_planning as up
from unified_planning.shortcuts import OneshotPlanner

from kg_adapt.planner.kg_adapt_domain import KGAdaptDomain

logger = logging.getLogger(__name__)

__all__ = ["PDDLPlanner"]


class PDDLPlanner:
    """Wrapper around unified_planning for PDDL planning."""

    def __init__(self, engine: str = "fast-downward") -> None:
        self.engine = engine
        up.shortcuts.get_environment().credits_stream = None
        self._domain = KGAdaptDomain()

    def solve_step(
        self,
        step: Any,
        kg: Any,
        current_room_id: Optional[str] = None,
        open_containers: Optional[Set[str]] = None,
    ) -> Optional[List[str]]:
        """Solve a deterministic task step using the KG-ADAPT domain.

        Builds a UP Problem via KGAdaptDomain (single-parent types, explicit
        ``holding`` fluent — no derived predicates) and solves with the
        configured engine.  Returns a list of action strings or None.
        """
        if kg is None:
            logger.warning("solve_step: kg is None for step %s", step.id)
            return None

        try:
            problem = self._domain.build_problem(
                kg=kg,
                goal_conditions=step.goal_conditions,
                current_room_id=current_room_id,
                open_containers=open_containers,
            )

            if not problem.goals:
                logger.warning("solve_step: no goals encoded for step %s", step.id)
                return None

            with OneshotPlanner(name=self.engine,
                                problem_kind=problem.kind) as planner:
                result = planner.solve(problem)
                if result.status in up.engines.results.POSITIVE_OUTCOMES:
                    return [str(a) for a in result.plan.actions]
                logger.warning(
                    "solve_step: planner returned %s for step %s",
                    result.status, step.id,
                )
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
