from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional
from kg_adapt.kg.graph import KnowledgeGraph
from kg_adapt.kg.belief_prior import KGBeliefPrior
from kg_adapt.kg.action_pruner import KGActionPruner
from kg_adapt.kg.transition_model import KGTransitionModel
from kg_adapt.kg.repair_engine import KGRepairEngine
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.planner.pddl_planner import PDDLPlanner
from kg_adapt.planner.pomdp_planner import POMDPPlanner, BeliefState
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.system_validator import SystemValidator

logger = logging.getLogger(__name__)

__all__ = ["KGAdaptAgent"]


class KGAdaptAgent:
    """Top-level KG-ADAPT execution loop.

    Coordinates all four KG roles:
    - KGBeliefPrior: initializes POMDP belief from KG edge weights
    - KGActionPruner: prunes infeasible actions before POMDP solve
    - KGTransitionModel: constrains T(s'|s,a) during POMDP planning
    - KGRepairEngine: repairs KG and resets belief after failures
    """

    def __init__(
        self,
        schema: HumanSchema,
        kg: Optional[KnowledgeGraph] = None,
        max_outer_steps: int = 200,
        max_inner_steps: int = 50,
        llm_client: Optional[Any] = None,
        llm_model: str = "deepseek-v3.2",
    ) -> None:
        self.schema = schema
        self.kg = kg or KnowledgeGraph()
        self.max_outer_steps = max_outer_steps
        self.max_inner_steps = max_inner_steps
        self.llm_client = llm_client
        self._pddl = PDDLPlanner()
        self._pomdp = POMDPPlanner()
        self._validator = SystemValidator(schema)
        self._belief_prior = KGBeliefPrior(self.kg)
        self._action_pruner = KGActionPruner(self.kg)
        self._transition = KGTransitionModel(self.kg)
        self._repair = KGRepairEngine(self.kg, llm_client=llm_client, llm_model=llm_model)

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
                    # Downgrade to POMDP and recalibrate
                    step.label = "U"
                    self._validator.record_execution(step.id, success=False)
                    self._validator.recalibrate(step.tag)
                    logger.info("Step %s downgraded D->U after PDDL failure", step.id)
                    continue
            else:
                success = self._run_u_step(step, env)
                if not success:
                    task_graph.mark_failed(step)
                    break

            self._validator.record_execution(step.id, success=True)
            task_graph.mark_done(step)

        return {
            "completed": task_graph.is_complete(),
            "outer_steps": outer_steps,
            "failed_steps": [s.id for s in task_graph.steps if s.status == "failed"],
        }

    def _run_d_step(self, step: TaskStep, env: Any) -> bool:
        """Run one deterministic PDDL step. Returns True on success."""
        plan = self._pddl.solve_step(step, kg=self.kg)
        if plan is None:
            return False
        obs = env.execute({"actions": plan})
        self.kg.update(obs)
        return obs.success

    def _run_u_step(self, step: TaskStep, env: Any) -> bool:
        """Run one uncertain POMDP step using all four KG roles."""
        # Role 1: KG as Belief Prior — initialize belief from KG
        if step.goal_conditions:
            inner = step.goal_conditions[0].split("(")[-1].rstrip(")")
            obj_id = inner.split(",")[0].strip()
        else:
            obj_id = None
        prior_dist = self._belief_prior.get_prior(obj_id, "on") if obj_id else {}
        current_belief = BeliefState(particles=prior_dist) if prior_dist else BeliefState()

        # Role 2: KG as Action Pruning — get pruned action space
        candidate_actions = (
            [
                {"action": "PickUp", "object": obj_id},
                {"action": "LookAt", "object": obj_id},
                {"action": "MoveToObject", "object": obj_id},
            ]
            if obj_id
            else [{"action": "observe"}]
        )
        pruned_actions = self._action_pruner.prune(candidate_actions, current_state={})
        action_names = [a["action"] for a in pruned_actions] if pruned_actions else ["observe"]

        # Build KGAdaptPOMDP environment for POMCP (Role 3: KG as Transition Model)
        pomdp_env = KGAdaptPOMDP(
            kg=self.kg,
            candidate_actions=action_names,
            goal_state=obj_id,
        )

        policy = self._pomdp.solve(current_belief, pomdp=pomdp_env)
        inner_steps = 0

        while inner_steps < self.max_inner_steps:
            inner_steps += 1
            action = policy(current_belief)
            obs = env.execute({"action": action})
            obs_str = "none" if action == "observe" else ("found" if obs.success else "not_found")
            current_belief = current_belief.update(
                action=action, observation={"obs": obs_str}, pomdp=pomdp_env
            )
            self.kg.update(obs)

            if not obs.success:
                logger.warning("U-step %s failed at inner step %d", step.id, inner_steps)
                # Role 4: KG as Repair — repair KG and reset belief
                repair_result = self._repair.repair(
                    {"action": action, "object": obj_id}, obs
                )
                if repair_result.reset_belief:
                    current_belief = BeliefState(particles=repair_result.reset_belief)

            if current_belief.is_converged():
                return True

        logger.warning("U-step %s exceeded max inner steps", step.id)
        return False
