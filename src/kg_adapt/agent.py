from __future__ import annotations
import json
import logging
from typing import Any, Dict, List, Optional, Tuple
from kg_adapt.kg.graph import KnowledgeGraph
from kg_adapt.kg.belief_prior import KGBeliefPrior
from kg_adapt.kg.action_pruner import KGActionPruner
from kg_adapt.kg.transition_model import KGTransitionModel
from kg_adapt.kg.repair_engine import KGRepairEngine
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.planner.pddl_planner import PDDLPlanner
from kg_adapt.planner.pomdp_planner import POMDPPlanner, BeliefState
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP
from kg_adapt.planner.room_search_pomdp import RoomSearchPOMDP
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.system_validator import SystemValidator
from kg_adapt.tagger.llm_annotator import LLMAnnotator
from kg_adapt.tagger.task_decomposer import DecomposedStep, LLMTaskDecomposer
from kg_adapt.tagger.predicate_tag import PredicateTag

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
        camera_coverage: float = 0.32,
        pomcp_simulations: int = 200,
        allow_d_to_u_downgrade: bool = True,
    ) -> None:
        self.schema = schema
        self.kg = kg or KnowledgeGraph()
        self.max_outer_steps = max_outer_steps
        self.max_inner_steps = max_inner_steps
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.camera_coverage = camera_coverage
        self.pomcp_simulations = pomcp_simulations
        self.allow_d_to_u_downgrade = allow_d_to_u_downgrade
        self._pddl = PDDLPlanner()
        self._pomdp = POMDPPlanner()
        self._validator = SystemValidator(schema)
        self._belief_prior = KGBeliefPrior(self.kg)
        self._action_pruner = KGActionPruner(self.kg)
        self._transition = KGTransitionModel(self.kg)
        self._repair = KGRepairEngine(self.kg, llm_client=llm_client, llm_model=llm_model)
        self._annotator: Optional[LLMAnnotator] = (
            LLMAnnotator(llm_client, model=llm_model) if llm_client is not None else None
        )
        self._decomposer: Optional[LLMTaskDecomposer] = (
            LLMTaskDecomposer(llm_client, model=llm_model) if llm_client is not None else None
        )

    def annotate_task(self, task_description: str, task_graph: TaskGraph) -> None:
        """Annotate task step certainties using LLM.

        For each step, calls LLMAnnotator with the predicate name and updates
        step.tag.certainty in-place. Skips always_uncertain predicates.
        No-op if no LLM client was provided.
        """
        if self._annotator is None:
            return

        predicates = list({
            s.tag.name for s in task_graph.steps
            if s.tag.name not in self.schema.always_uncertain
        })
        if not predicates:
            return

        kg_context = {
            "nodes": [n.id for n in self.kg.get_all_nodes()],
            "edge_count": len(self.kg._edges),
        }
        tags = self._annotator.annotate(task_description, predicates, kg_context)

        for step in task_graph.steps:
            if step.tag.name in self.schema.always_uncertain:
                continue
            if step.tag.name in tags:
                step.tag.certainty = tags[step.tag.name].certainty
                step.tag.source = tags[step.tag.name].source
                step.tag.evidence = tags[step.tag.name].evidence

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
                    if self.allow_d_to_u_downgrade:
                        # Downgrade to POMDP and recalibrate
                        step.label = "U"
                        self._validator.record_execution(step.tag.name, success=False)
                        self._validator.recalibrate(step.tag)
                        logger.info("Step %s downgraded D->U after PDDL failure", step.id)
                        continue
                    else:
                        self._validator.record_execution(step.tag.name, success=False)
                        task_graph.mark_failed(step)
                        break
            else:
                success = self._run_u_step(step, env)
                if not success:
                    self._validator.record_execution(step.tag.name, success=False)
                    task_graph.mark_failed(step)
                    break

            self._validator.record_execution(step.tag.name, success=True)
            task_graph.mark_done(step)

        return {
            "completed": task_graph.is_complete(),
            "outer_steps": outer_steps,
            "failed_steps": [s.id for s in task_graph.steps if s.status == "failed"],
        }

    def _run_d_step(self, step: TaskStep, env: Any) -> bool:
        """Run one deterministic PDDL step. Returns True on success."""
        current_room_id = (
            env.get_current_room_id() if hasattr(env, "get_current_room_id") else None
        )
        open_containers = (
            env.get_open_containers() if hasattr(env, "get_open_containers") else None
        )
        plan = self._pddl.solve_step(
            step, kg=self.kg,
            current_room_id=current_room_id,
            open_containers=open_containers,
        )
        if plan is None:
            # PDDL couldn't encode the goal (e.g. done(X), no room nodes in KG).
            # Fall back to direct goal execution via the environment.
            logger.info("D-step %s: planner returned None, falling back to goal execution", step.id)
            return self._execute_goal_conditions(step, env)
        if len(plan) == 0:
            logger.info("D-step %s: empty plan (goal pre-satisfied), verifying via env", step.id)
            return self._execute_goal_conditions(step, env)

        # Execute using UP action dispatcher if available, else legacy format
        if hasattr(env, "execute_up_plan"):
            obs = env.execute_up_plan(plan, kg=self.kg)
        else:
            obs = env.execute({"actions": plan}, kg=self.kg)
        self.kg.update(obs)
        return obs.success

    def _execute_goal_conditions(self, step: TaskStep, env: Any) -> bool:
        """Execute all goal conditions of a step via AchieveGoal actions."""
        for goal_cond in step.goal_conditions:
            obs = env.execute({"action": "AchieveGoal", "goal": goal_cond}, kg=self.kg)
            self.kg.update(obs)
            if not obs.success:
                return False
        return True

    def _run_u_step(self, step: TaskStep, env: Any) -> bool:
        """Run one uncertain POMDP step using all four KG roles."""
        # Role 1: KG as Belief Prior — initialize belief from KG
        if step.goal_conditions:
            inner = step.goal_conditions[0].split("(")[-1].rstrip(")")
            obj_id = inner.split(",")[0].strip()
        else:
            obj_id = None

        # --- Placeholder path: object not yet known in KG → category-level search ---
        if obj_id and obj_id.startswith("?"):
            category = obj_id[1:]
            found_id = self._search_rooms_for_category(category, env)
            if not found_id:
                logger.warning(
                    "U-step %s: no node with category '%s' found in any room",
                    step.id, category,
                )
                return False
            step.goal_conditions = [
                gc.replace(obj_id, found_id) for gc in step.goal_conditions
            ]
            return self._execute_goal_conditions(step, env)

        # --- Partial KG path: object location unknown, search rooms first ---
        if obj_id and not self.kg.get_edges(obj_id):
            found = self._search_rooms_for_object(obj_id, env)
            if not found:
                logger.warning("U-step %s: object %s not found in any room", step.id, obj_id)
                return False
            return self._execute_goal_conditions(step, env)

        # --- Full KG path: object location known, use POMCP ---
        prior_dist = self._belief_prior.get_prior(obj_id, "on") if obj_id else {}
        current_belief = BeliefState(particles=prior_dist) if prior_dist else BeliefState()

        # Role 2: KG as Action Pruning — get pruned action space
        # Use observation-only actions for the localization phase;
        # PickUp is reserved for _execute_goal_conditions after convergence.
        candidate_actions = (
            [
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
            obj_id=obj_id,
        )

        policy = self._pomdp.solve(current_belief, pomdp=pomdp_env)
        inner_steps = 0

        while inner_steps < self.max_inner_steps:
            inner_steps += 1
            action = policy(current_belief)
            # Build full action dict with object id for env.execute()
            if action == "observe":
                env_action = {"action": "observe"}
            else:
                env_action = {"action": action, "object": obj_id} if obj_id else {"action": action}
            obs = env.execute(env_action)
            obs_str = "none" if action == "observe" else ("found" if obs.success else "not_found")

            # Early exit: observation succeeded → object confirmed, execute goal now
            if obs.success and action != "observe":
                logger.info("U-step %s: object confirmed at inner step %d, executing goal",
                            step.id, inner_steps)
                return self._execute_goal_conditions(step, env)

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
                # Belief converged: object found, now execute the actual manipulation
                return self._execute_goal_conditions(step, env)

        logger.warning("U-step %s exceeded max inner steps", step.id)
        return False

    def _search_rooms_for_object(self, obj_id: str, env: Any) -> bool:
        """Search rooms via POMCP until obj_id appears in KG.

        Uses a RoomSearchPOMDP where states = rooms and observations = whether
        the camera scan reveals obj_id.  Initial belief is seeded from the LLM
        semantic prior over room types for this object category.

        Returns True if object found, False if all rooms exhausted.
        """
        obj_node = self.kg.get_node(obj_id)
        obj_category = obj_node.attributes.get("category", obj_id) if obj_node else obj_id
        if obj_category == obj_id and hasattr(env, "get_node_category"):
            real_cat = env.get_node_category(obj_id)
            if real_cat:
                obj_category = real_cat

        found, _ = self._run_room_search_pomcp(
            env=env,
            obj_category=obj_category,
            found_check=lambda: bool(self.kg.get_edges(obj_id)),
        )
        return found

    def _search_rooms_for_category(self, category: str, env: Any) -> Optional[str]:
        """Search rooms via POMCP until a node with matching category appears in KG.

        Returns the node id of the best match (highest certainty), or None.
        """
        def _found_check() -> bool:
            return bool(self.kg.get_nodes_by_category(category))

        found, _ = self._run_room_search_pomcp(
            env=env,
            obj_category=category,
            found_check=_found_check,
        )
        if found:
            matches = self.kg.get_nodes_by_category(category)
            return max(matches, key=lambda n: n.certainty).id if matches else None
        return None

    def _build_room_belief(self, obj_category: str) -> Tuple[List[Any], BeliefState]:
        """Build initial room belief from LLM semantic prior.

        Returns (room_nodes, BeliefState) where BeliefState.particles maps
        room_id (str) → probability.

        LLM rank → Zipf probabilities: rank k gets weight 1/k, normalised.
        Falls back to uniform if no LLM or no room nodes.
        """
        room_nodes = [
            n for n in self.kg.get_all_nodes()
            if n.attributes.get("subtype") == "room"
        ]
        if not room_nodes:
            return room_nodes, BeliefState(particles={})

        ranked = self._rank_rooms_by_llm(obj_category, room_nodes)

        # Zipf weights: rank-1 room gets weight 1/1, rank-2 gets 1/2, etc.
        rank_weight: Dict[str, float] = {}
        for rank, node in enumerate(ranked, start=1):
            rank_weight[str(node.id)] = 1.0 / rank
        total = sum(rank_weight.values())
        particles = {rid: w / total for rid, w in rank_weight.items()}
        return room_nodes, BeliefState(particles=particles)

    def _run_room_search_pomcp(
        self,
        env: Any,
        obj_category: str,
        found_check: Any,
    ) -> Tuple[bool, int]:
        """Core POMCP-driven room search loop.

        POMCP selects which room to visit next based on the posterior belief
        over "which room contains the target object".  After each visit the
        camera observation (found / not_found) updates the belief via Bayes'
        rule.  The loop continues until the object is found or the belief is
        exhausted (all probability mass spread over visited-but-empty rooms).

        Parameters
        ----------
        env          : environment with execute({"action": "WalkToRoom_X"})
        obj_category : human-readable object category (for LLM prior + logging)
        found_check  : callable() → bool  — returns True once the target is
                       visible in the KG

        Returns (found: bool, rooms_visited: int).
        """
        room_nodes, belief = self._build_room_belief(obj_category)
        if not room_nodes:
            logger.warning("_run_room_search_pomcp: no room nodes in KG")
            return False, 0

        room_ids = [str(n.id) for n in room_nodes]
        pomdp_env = RoomSearchPOMDP(
            room_ids=room_ids,
            initial_probs=dict(belief.particles),
            p_obs=self.camera_coverage,
        )

        visits = 0
        visited_rooms: set = set()
        # Cap at number of unique rooms to avoid revisiting exhausted rooms.
        max_visits = min(self.max_inner_steps, len(room_ids))
        while visits < max_visits:
            # Re-build policy from updated belief at each step so POMCP uses fresh
            # information (small state space → cheap to rebuild each iteration).
            # Filter out already-visited rooms from belief to avoid revisiting.
            if visited_rooms:
                remaining = {rid: p for rid, p in belief.particles.items()
                             if rid not in visited_rooms}
                if remaining:
                    total = sum(remaining.values())
                    belief = BeliefState(
                        particles={rid: p / total for rid, p in remaining.items()}
                    )
                else:
                    break  # All rooms exhausted

            policy = self._pomdp.make_room_search_policy(
                belief, pomdp_env, n_simulations=self.pomcp_simulations
            )
            action = policy(belief)           # e.g. "WalkToRoom_3"
            room_id_str = action[len("WalkToRoom_"):]
            visited_rooms.add(room_id_str)

            obs = env.execute({"action": action})
            self.kg.update(obs)
            visits += 1

            if found_check():
                logger.info(
                    "_run_room_search_pomcp: '%s' found in room %s after %d visits",
                    obj_category, room_id_str, visits,
                )
                return True, visits

            # Bayesian belief update: object NOT seen after visiting room_id_str
            obs_token = "not_found"
            belief = belief.update(
                action=action,
                observation={"obs": obs_token},
                pomdp=pomdp_env,
            )
            logger.debug(
                "_run_room_search_pomcp: visited room %s, not found. "
                "top belief: %s",
                room_id_str,
                sorted(belief.particles.items(), key=lambda kv: -kv[1])[:3],
            )

            # Early exit: belief completely flat and all rooms visited
            if visits >= len(room_ids) and max(belief.particles.values(), default=0) < 0.15:
                logger.info(
                    "_run_room_search_pomcp: belief exhausted after %d visits, "
                    "object '%s' not found",
                    visits, obj_category,
                )
                break

        return False, visits

    def _rank_rooms_by_llm(self, obj_category: str,
                           room_nodes: List[Any]) -> List[Any]:
        """Use LLM to rank rooms by likelihood of containing obj_category.

        Returns room_nodes reordered (most likely first).
        Falls back to random shuffle if no LLM client (true No-LLM baseline),
        or original order if LLM fails.
        """
        import random as _random
        if self.llm_client is None or not room_nodes:
            # True random baseline: shuffle so No-LLM ≠ any fixed ordering
            shuffled = list(room_nodes)
            _random.shuffle(shuffled)
            return shuffled

        room_types = [n.attributes.get("room_type", f"room_{n.id}") for n in room_nodes]
        type_to_nodes: Dict[str, List[Any]] = {}
        for n in room_nodes:
            rt = n.attributes.get("room_type", f"room_{n.id}")
            type_to_nodes.setdefault(rt, []).append(n)

        prompt = (
            f"A robot needs to find a '{obj_category}' object in a house.\n"
            f"Available rooms: {room_types}\n"
            f"Rank these rooms from most to least likely to contain '{obj_category}'.\n"
            f"Respond ONLY with a JSON array of room type strings, e.g. "
            f'["Kitchen", "Bedroom", "Livingroom"]'
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            ranked_types: List[str] = json.loads(
                resp.choices[0].message.content.strip()
            )
            ordered: List[Any] = []
            seen_ids: set = set()
            for rt in ranked_types:
                for n in type_to_nodes.get(rt, []):
                    if n.id not in seen_ids:
                        ordered.append(n)
                        seen_ids.add(n.id)
            # Append any rooms not mentioned by LLM
            for n in room_nodes:
                if n.id not in seen_ids:
                    ordered.append(n)
            logger.info("_rank_rooms_by_llm: %s → %s",
                        obj_category,
                        [n.attributes.get("room_type", n.id) for n in ordered])
            return ordered
        except Exception as exc:
            logger.warning("_rank_rooms_by_llm failed (%s), using default order", exc)
            return room_nodes

    def _ground_step(self, spec: DecomposedStep) -> Tuple[str, str, str]:
        """Ground one DecomposedStep → (goal_condition_str, child_id, parent_id).

        Objects already in the KG are resolved to their highest-certainty node.
        Unknown objects become '?Category' placeholders for lazy resolution.
        """
        parent_nodes = self.kg.get_nodes_by_category(spec.parent_category)
        parent_id: str = (
            max(parent_nodes, key=lambda n: n.certainty).id
            if parent_nodes
            else "?" + spec.parent_category
        )
        child_nodes = self.kg.get_nodes_by_category(spec.child_category)
        child_id: str = (
            max(child_nodes, key=lambda n: n.certainty).id
            if child_nodes
            else "?" + spec.child_category
        )
        return f"{spec.relation}({child_id},{parent_id})", child_id, parent_id

    def decompose_and_run(
        self, goal_description: str, env: Any
    ) -> Dict[str, Any]:
        """Decompose a natural-language goal via LLM and execute it.

        Requires an LLM client to have been provided at construction time.

        Args:
            goal_description: Human-readable task goal, e.g. "prepare breakfast".
            env: Environment object with an ``execute`` method.

        Returns:
            Same dict as :meth:`run`: ``{"completed", "outer_steps", "failed_steps"}``.

        Raises:
            RuntimeError: If no LLM client was configured.
        """
        if self._decomposer is None:
            raise RuntimeError("No LLM client configured: cannot decompose goal")

        kg_categories = list({
            n.attributes["category"]
            for n in self.kg.get_all_nodes()
            if "category" in n.attributes
        })
        decomposed = self._decomposer.decompose(goal_description, kg_categories)
        if not decomposed:
            logger.warning("decompose_and_run: LLM returned no steps for '%s'", goal_description)
            return {"completed": False, "outer_steps": 0, "failed_steps": []}

        steps: List[TaskStep] = []
        for i, spec in enumerate(decomposed):
            goal_cond, _, _ = self._ground_step(spec)
            tag = PredicateTag(
                name=spec.predicate_name,
                certainty=spec.certainty_hint,
                source="llm",
            )
            steps.append(
                TaskStep(
                    id=f"{spec.predicate_name}_{i}",
                    goal_conditions=[goal_cond],
                    tag=tag,
                )
            )

        task_graph = TaskGraph(steps=steps)
        self.annotate_task(goal_description, task_graph)
        return self.run(task_graph, env)

