from __future__ import annotations
import logging
from typing import Any, Dict, Optional
from kg_adapt.kg.graph import KnowledgeGraph
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.planner.pddl_planner import PDDLPlanner
from kg_adapt.planner.pomdp_planner import POMDPPlanner, BeliefState
from kg_adapt.tagger.human_schema import HumanSchema

logger = logging.getLogger(__name__)

__all__ = ["KGAdaptAgent"]


class KGAdaptAgent:
    """Top-level KG-ADAPT execution loop."""

    def __init__(
        self,
        schema: HumanSchema,
        max_outer_steps: int = 200,
        max_inner_steps: int = 50,
        llm_client: Optional[Any] = None,
    ) -> None:
        self.schema = schema
        self.max_outer_steps = max_outer_steps
        self.max_inner_steps = max_inner_steps
        self.llm_client = llm_client
        self._pddl = PDDLPlanner()
        self._pomdp = POMDPPlanner()

    def run(self, task_graph: TaskGraph, env: Any) -> Dict[str, Any]:
        """Execute the annotated task graph."""
        outer_steps = 0

        while not task_graph.is_complete() and outer_steps < self.max_outer_steps:
            outer_steps += 1
            step = task_graph.next_step()

            if step is None:
                break

            if step.label == "D":
                success = self._run_d_step(step, env)
                if not success:
                    step.label = "U"
                    logger.info("Step %s downgraded D->U after PDDL failure", step.id)
                    continue
            else:
                success = self._run_u_step(step, env)
                if not success:
                    task_graph.mark_failed(step)
                    break

            task_graph.mark_done(step)

        return {
            "completed": task_graph.is_complete(),
            "outer_steps": outer_steps,
            "failed_steps": [s.id for s in task_graph.steps if s.status == "failed"],
        }

    def _run_d_step(self, step: TaskStep, env: Any) -> bool:
        """Run one deterministic PDDL step. Returns True on success."""
        plan = self._pddl.solve_step(step, kg=None)
        if plan is None:
            return False
        obs = env.execute({"actions": plan})
        return obs.success

    def _run_u_step(self, step: TaskStep, env: Any) -> bool:
        """Run one uncertain POMDP step. Returns True when subgoal reached."""
        policy = self._pomdp.solve(BeliefState())
        current_belief = BeliefState()
        inner_steps = 0

        while inner_steps < self.max_inner_steps:
            inner_steps += 1
            action = policy(current_belief)
            obs = env.execute({"action": action})
            current_belief = current_belief.update(action, obs.state)

            if not obs.success:
                logger.warning("U-step %s failed at inner step %d", step.id, inner_steps)

            if current_belief.is_converged():
                return True

        logger.warning("U-step %s exceeded max inner steps", step.id)
        return False
