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
        """Solve a deterministic task step. Returns list of actions or None."""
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
