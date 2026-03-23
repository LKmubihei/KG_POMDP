from __future__ import annotations
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple
from kg_adapt.kg.graph import KnowledgeGraph
from kg_adapt.kg.belief_prior import KGBeliefPrior
from kg_adapt.kg.action_pruner import KGActionPruner
from kg_adapt.kg.transition_model import KGTransitionModel
from kg_adapt.kg.repair_engine import KGRepairEngine
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.planner.dynamic_pomdp_compiler import DynamicPOMDPCompiler, SearchContext
from kg_adapt.planner.pomdp_planner import POMDPPlanner, BeliefState
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP
from kg_adapt.perception.observation_calibrator import ObservationCalibrator
from kg_adapt.routing.certainty_router import CertaintyRouter, RouteDecision
from kg_adapt.search.dynamic_search_backend import DynamicSearchBackend
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.system_validator import SystemValidator
from kg_adapt.tagger.llm_annotator import LLMAnnotator
from kg_adapt.tagger.task_decomposer import DecomposedStep, LLMTaskDecomposer
from kg_adapt.tagger.predicate_tag import PredicateTag

logger = logging.getLogger(__name__)

__all__ = ["KGAdaptAgent"]

_ANCHOR_CATEGORIES = {
    "CounterTop", "DiningTable", "Desk", "Sofa", "Faucet",
    "Shelf", "Cabinet", "Drawer", "Refrigerator", "Bathtub",
    "Bed", "Dresser", "SinkBasin", "GarbageCan", "Microwave",
    "StoveBurner", "CoffeeTable", "SideTable", "Ottoman",
    "LaundryHamper", "Safe", "Toilet", "Fridge", "TVStand",
    "Chair", "ArmChair", "Stool", "DogBed", "Box",
}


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
        llm_model: str = "gpt-5",
        camera_coverage: float = 0.32,
        pomcp_simulations: int = 200,
        allow_d_to_u_downgrade: bool = True,
        direct_score_threshold: float = 0.8,
        direct_margin_threshold: float = 0.15,
        direct_failure_penalty: float = 0.2,
        local_search_mode: str = "dynamic",
        max_search_distance_m: Optional[float] = None,
        distance_cost_scale: float = 1.0,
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
        self.direct_score_threshold = direct_score_threshold
        self.direct_margin_threshold = direct_margin_threshold
        self.direct_failure_penalty = direct_failure_penalty
        self.local_search_mode = local_search_mode
        self.max_search_distance_m = max_search_distance_m
        self.distance_cost_scale = distance_cost_scale
        self._pomdp = POMDPPlanner()
        self._validator = SystemValidator(schema)
        self._belief_prior = KGBeliefPrior(self.kg)
        self._action_pruner = KGActionPruner(self.kg)
        self._transition = KGTransitionModel(self.kg)
        self._observation_calibrator = ObservationCalibrator()
        self._dynamic_compiler = DynamicPOMDPCompiler()
        self._dynamic_search = DynamicSearchBackend(
            compiler=self._dynamic_compiler,
            planner=self._pomdp,
            calibrator=self._observation_calibrator,
            n_simulations=pomcp_simulations,
            max_steps=max_inner_steps,
        )
        self._router = CertaintyRouter(
            self.kg,
            schema=schema,
            direct_score_threshold=direct_score_threshold,
            direct_margin_threshold=direct_margin_threshold,
        )
        self._repair = KGRepairEngine(self.kg, llm_client=llm_client, llm_model=llm_model)
        self._annotator: Optional[LLMAnnotator] = (
            LLMAnnotator(llm_client, model=llm_model) if llm_client is not None else None
        )
        self._decomposer: Optional[LLMTaskDecomposer] = (
            LLMTaskDecomposer(llm_client, model=llm_model) if llm_client is not None else None
        )
        self.llm_call_count: int = 0
        self.plan_time_s: float = 0.0
        self.d_step_attempts: int = 0
        self.d_step_successes: int = 0
        self.search_step_attempts: int = 0
        self.search_step_successes: int = 0
        self.local_search_calls: int = 0
        self.local_search_successes: int = 0
        self.local_search_actions: int = 0
        self.local_search_recompiles: int = 0
        self.direct_recovery_successes: int = 0
        self.route_reason_counts: Dict[str, int] = {}

    def annotate_task(self, task_description: str, task_graph: TaskGraph) -> None:
        """Annotate task step certainties using LLM at grounded-step level.

        Each step is annotated individually using its grounded goal condition
        (e.g. "on(apple_1,counter_kitchen)") rather than just the predicate
        type name. This allows the LLM to distinguish steps that share the
        same predicate but differ in object/location certainty.

        Falls back to predicate-type annotation if LLM is unavailable.
        No-op if no LLM client was provided.
        """
        if self._annotator is None:
            return

        # Build richer KG context so LLM can judge which objects have known locations
        known_locations = {}
        for n in self.kg.get_all_nodes():
            edges = self.kg.get_edges(n.id)
            if edges:
                best = max(edges, key=lambda e: e.weight)
                known_locations[n.id] = {
                    "parent": best.dst,
                    "relation": best.relation,
                    "certainty": best.weight,
                }
        kg_context = {
            "known_locations": known_locations,
            "total_nodes": len(self.kg.get_all_nodes()),
            "total_edges": len(self.kg._edges),
        }

        # Build grounded predicate keys: "on(apple_1,counter_kitchen)"
        # Use step.id as the key so each step gets its own annotation.
        grounded_predicates = []
        step_key_map: Dict[str, str] = {}  # step.id -> grounded key
        # Track which steps have KG evidence — only those are candidates for D-step upgrade.
        # Steps whose target object has NO edges in the current KG cannot be deterministically
        # executed: annotating them as high-certainty would cause a spurious D→U downgrade
        # that shifts the RNG state and degrades POMDP performance.
        steps_with_kg_evidence: set = set()
        for step in task_graph.steps:
            if step.tag.name in self.schema.always_uncertain:
                continue
            obj_id = self._extract_object_id(step)
            if obj_id and self.kg.get_edges(obj_id):
                steps_with_kg_evidence.add(step.id)
            # Use first goal condition as the grounded key, fall back to tag name
            grounded_key = step.goal_conditions[0] if step.goal_conditions else step.tag.name
            grounded_predicates.append(grounded_key)
            step_key_map[step.id] = grounded_key

        if not grounded_predicates:
            return

        tags = self._annotator.annotate(task_description, grounded_predicates, kg_context)
        self.llm_call_count += 1

        for step in task_graph.steps:
            if step.tag.name in self.schema.always_uncertain:
                continue
            grounded_key = step_key_map.get(step.id)
            if grounded_key and grounded_key in tags:
                new_certainty = tags[grounded_key].certainty
                # When the KG has no memory of this object's location the robot
                # must search regardless of LLM confidence.  Allow the LLM to
                # LOWER certainty (it may recognise the step is semantically
                # ambiguous), but block UPGRADES that would route a no-evidence
                # step as D-step and trigger a spurious D→U fallback.
                if step.id not in steps_with_kg_evidence:
                    new_certainty = min(step.tag.certainty, new_certainty)
                step.tag.certainty = new_certainty
                step.tag.source = tags[grounded_key].source
                step.tag.evidence = tags[grounded_key].evidence

    def run(self, task_graph: TaskGraph, env: Any,
            staleness_lambda: float = 0.9) -> Dict[str, Any]:
        """Execute the annotated task graph.

        Args:
            task_graph: Annotated task graph to execute.
            env: Environment object.
            staleness_lambda: Temporal decay factor per task (default 0.9).
                              Applied once at the start of each run() call.
        """
        # Apply temporal staleness decay at task boundary
        self.plan_time_s = 0.0
        self.d_step_attempts = 0
        self.d_step_successes = 0
        self.search_step_attempts = 0
        self.search_step_successes = 0
        self.local_search_calls = 0
        self.local_search_successes = 0
        self.local_search_actions = 0
        self.local_search_recompiles = 0
        self.direct_recovery_successes = 0
        self.route_reason_counts = {}
        self.kg.start_new_task(lambda_=staleness_lambda)
        outer_steps = 0
        budget_exhausted = False

        try:
            while not task_graph.is_complete() and outer_steps < self.max_outer_steps:
                outer_steps += 1
                step = task_graph.next_step()

                if step is None:
                    break

                grounded_key = step.goal_conditions[0] if step.goal_conditions else step.tag.name
                obj_id = self._extract_object_id(step)
                decision = self._decide_route(step)
                success = False

                if decision.mode == "direct":
                    success = self._run_direct_step(step, env, decision=decision)
                    self._validator.record_execution(grounded_key, success=success)
                    if success:
                        self._validator.recalibrate(
                            step.tag,
                            staleness=self.kg.staleness(obj_id, staleness_lambda) if obj_id else 1.0,
                            grounded_key=grounded_key,
                        )
                        task_graph.mark_done(step)
                        continue

                    if decision.best_edge is not None and obj_id is not None:
                        self.kg.penalize_location(
                            obj_id,
                            decision.best_edge.dst,
                            relation=decision.best_edge.relation,
                            factor=self.direct_failure_penalty,
                            reason="direct_failure",
                        )

                    if not self.allow_d_to_u_downgrade:
                        task_graph.mark_failed(step)
                        break

                    logger.info("Step %s direct execution failed; falling back to search", step.id)
                    success = self._run_search_step(step, env)
                    self._validator.record_execution(grounded_key, success=success)
                    if not success:
                        task_graph.mark_failed(step)
                        break

                    self._validator.recalibrate(
                        step.tag,
                        staleness=self.kg.staleness(obj_id, staleness_lambda) if obj_id else 1.0,
                        grounded_key=grounded_key,
                    )
                    self.direct_recovery_successes += 1
                    task_graph.mark_done(step)
                    continue

                success = self._run_search_step(step, env)
                self._validator.record_execution(grounded_key, success=success)
                if not success:
                    task_graph.mark_failed(step)
                    break

                self._validator.recalibrate(
                    step.tag,
                    staleness=self.kg.staleness(obj_id, staleness_lambda) if obj_id else 1.0,
                    grounded_key=grounded_key,
                )
                task_graph.mark_done(step)
        except RuntimeError as exc:
            if str(exc) != "budget_exhausted":
                raise
            budget_exhausted = True

        return {
            "completed": task_graph.is_complete() and not budget_exhausted,
            "outer_steps": outer_steps,
            "failed_steps": [s.id for s in task_graph.steps if s.status == "failed"],
            "llm_calls": self.llm_call_count,
            "plan_time_s": round(self.plan_time_s, 3),
            "error": "budget_exhausted" if budget_exhausted else "",
            "direct_step_rate": (
                self.d_step_successes / self.d_step_attempts
                if self.d_step_attempts > 0 else None
            ),
            "d_step_rate": (
                self.d_step_successes / self.d_step_attempts
                if self.d_step_attempts > 0 else None
            ),
            "search_step_rate": (
                self.search_step_successes / self.search_step_attempts
                if self.search_step_attempts > 0 else None
            ),
            "n_direct_steps": self.d_step_attempts,
            "n_search_steps": self.search_step_attempts,
            "local_search_calls": self.local_search_calls,
            "local_search_successes": self.local_search_successes,
            "local_search_actions": self.local_search_actions,
            "local_search_recompiles": self.local_search_recompiles,
            "direct_recovery_successes": self.direct_recovery_successes,
            "route_reasons": dict(self.route_reason_counts),
        }

    def preview_routes(self, task_graph: TaskGraph) -> Dict[str, int]:
        """Classify steps with the current KG and return route counts."""
        counts = {"direct": 0, "search": 0}
        for step in task_graph.steps:
            decision = self._decide_route(step, record_reason=False)
            step.label = "D" if decision.mode == "direct" else "U"
            counts[decision.mode] += 1
        return counts

    def _decide_route(self, step: TaskStep, record_reason: bool = True) -> RouteDecision:
        decision = self._router.decide(step)
        step.label = "D" if decision.mode == "direct" else "U"
        if record_reason:
            self.route_reason_counts[decision.reason] = self.route_reason_counts.get(decision.reason, 0) + 1
        return decision

    def _extract_object_id(self, step: TaskStep) -> Optional[str]:
        if not step.goal_conditions:
            return None
        goal = step.goal_conditions[0]
        if "(" not in goal:
            return None
        inner = goal.split("(", 1)[1].rstrip(")")
        args = [part.strip() for part in inner.split(",") if part.strip()]
        return args[0] if args else None

    def _run_direct_step(
        self,
        step: TaskStep,
        env: Any,
        decision: Optional[RouteDecision] = None,
    ) -> bool:
        """Run one deterministic step via persistent-KG direct execution.

        Direct execution is chosen only when the persistent KG has a confident,
        sufficiently unambiguous current location for the target object.
        """
        self.d_step_attempts += 1
        obj_id = self._extract_object_id(step)
        if obj_id and not self.kg.get_edges(obj_id):
            logger.info(
                "Direct step %s: object %s location unknown in KG, returning False",
                step.id, obj_id,
            )
            return False
        success = self._execute_goal_conditions(step, env)
        if success:
            self.d_step_successes += 1
        return success

    def _execute_goal_conditions(self, step: TaskStep, env: Any) -> bool:
        """Execute all goal conditions of a step via AchieveGoal actions."""
        for goal_cond in step.goal_conditions:
            obs = env.execute({"action": "AchieveGoal", "goal": goal_cond}, kg=self.kg)
            self.kg.update(obs)
            if not obs.success:
                return False
        return True

    def _run_search_step(self, step: TaskStep, env: Any) -> bool:
        """Run one search step using the fallback backend."""
        self.search_step_attempts += 1
        if step.goal_conditions:
            inner = step.goal_conditions[0].split("(")[-1].rstrip(")")
            obj_id = inner.split(",")[0].strip()
        else:
            obj_id = None

        # --- Placeholder path: object not yet known in KG → category-level search ---
        if obj_id and obj_id.startswith("?"):
            category = obj_id[1:]
            found_id = self._search_anchors_for_category(category, env)
            if not found_id:
                logger.warning(
                    "Search step %s: no node with category '%s' found via anchor search",
                    step.id, category,
                )
                return False
            step.goal_conditions = [
                gc.replace(obj_id, found_id) for gc in step.goal_conditions
            ]
            success = self._execute_goal_conditions(step, env)
            if success:
                self.search_step_successes += 1
            return success

        found = self._search_receptacles_for_object(obj_id, env)
        if not found:
            logger.warning(
                "Search step %s: anchor-first search failed for %s",
                step.id, obj_id,
            )
            return False

        success = self._execute_goal_conditions(step, env)
        if success:
            self.search_step_successes += 1
        return success

    def _run_d_step(self, step: TaskStep, env: Any) -> bool:
        """Backward-compatible alias for direct execution."""
        return self._run_direct_step(step, env)

    def _run_u_step(self, step: TaskStep, env: Any) -> bool:
        """Backward-compatible alias for search execution."""
        return self._run_search_step(step, env)

    def _search_rooms_for_object(self, obj_id: str, env: Any) -> bool:
        """Walk rooms in LLM-ranked order until anchor candidates appear in KG.

        Room navigation is a sequential discovery strategy, not a POMDP decision.
        Going to a room does not update any belief distribution — only
        inspect_anchor / open_container actions do.  After a room visit updates
        the KG (via env.execute + kg.update), the anchor-level MOMDP takes over.
        """
        obj_node = self.kg.get_node(obj_id)
        obj_category = obj_node.attributes.get("category", obj_id) if obj_node else obj_id
        if obj_category == obj_id and hasattr(env, "get_node_category"):
            real_cat = env.get_node_category(obj_id)
            if real_cat:
                obj_category = real_cat

        room_nodes, belief = self._build_room_belief(obj_category)
        if not room_nodes:
            logger.warning("_search_rooms_for_object: no room nodes in KG for %s", obj_id)
            return False

        ranked = sorted(room_nodes, key=lambda n: -belief.particles.get(str(n.id), 0.0))
        max_rooms = min(self.max_inner_steps, len(ranked))
        for node in ranked[:max_rooms]:
            room_id = str(node.id)
            obs = env.execute({"action": f"WalkToRoom_{room_id}"})
            self.kg.update(obs)
            if self.kg.candidate_locations(obj_id):
                logger.info("_search_rooms_for_object: %s found KG candidates after room %s", obj_id, room_id)
                return True
        logger.warning("_search_rooms_for_object: %s not found after %d rooms", obj_id, max_rooms)
        return False

    def _search_receptacles_for_object(self, obj_id: str, env: Any,
                                        alpha: float = 0.7) -> bool:
        """Run the configured anchor-first local search backend for obj_id."""
        self.local_search_calls += 1
        obj_node = self.kg.get_node(obj_id)
        obj_category = obj_node.attributes.get("category", obj_id) if obj_node else obj_id
        if obj_category == obj_id and hasattr(env, "get_node_category"):
            real_cat = env.get_node_category(obj_id)
            if real_cat:
                obj_category = real_cat
        anchor_nodes, anchor_belief = self._build_anchor_belief(obj_category)
        if self.local_search_mode == "heuristic":
            result = self._search_receptacles_heuristic(
                obj_id,
                env,
                obj_category=obj_category,
                anchor_nodes=anchor_nodes,
                anchor_belief=anchor_belief,
                alpha=alpha,
            )
            self.local_search_actions += result["actions"]
            if result["success"]:
                self.local_search_successes += 1
            logger.info(
                "_search_receptacles_for_object(heuristic): %s success=%s actions=%d",
                obj_id, result["success"], result["actions"],
            )
            return result["success"]

        """Compile and solve an anchor-level local POMDP for obj_id."""
        if not self.kg.get_edges(obj_id) and not anchor_nodes:
            return False

        current_room = env.get_current_room_id() if hasattr(env, "get_current_room_id") else None
        memory_candidates = self.kg.candidate_locations(obj_id)
        ctx = SearchContext(
            object_id=obj_id,
            object_category=obj_category,
            relation="on",
            current_room_id=current_room,
            open_container_ids=sorted(env.get_open_containers()) if hasattr(env, "get_open_containers") else [],
            semantic_anchor_prior=dict(anchor_belief.particles),
            max_candidate_states=max(
                1,
                len(anchor_nodes),
                len(memory_candidates),
            ),
            camera_coverage=self.camera_coverage,
            distance_cost_scale=self.distance_cost_scale,
            max_cumulative_distance_m=self.max_search_distance_m,
        )
        result = self._dynamic_search.search(
            ctx=ctx,
            env=env,
            kg=self.kg,
            found_check=self._make_fresh_localization_check(obj_id),
        )
        self.plan_time_s += result.plan_time_s
        self.local_search_actions += result.n_actions
        self.local_search_recompiles += result.n_recompiles
        if result.success:
            self.local_search_successes += 1
        logger.info(
            "_search_receptacles_for_object(dynamic): %s success=%s actions=%d recompiles=%d",
            obj_id, result.success, result.n_actions, result.n_recompiles,
        )
        return result.success

    def _search_receptacles_heuristic(self, obj_id: str, env: Any,
                                      obj_category: str,
                                      anchor_nodes: List[Any],
                                      anchor_belief: BeliefState,
                                      alpha: float = 0.7) -> Dict[str, Any]:
        """Static heuristic local search over candidate anchors."""
        ranked = self.kg.candidate_locations(obj_id)
        semantic_ranking: List[tuple[str, float]] = []
        if not ranked:
            semantic_ranking = [
                (str(node.id), anchor_belief.particles.get(str(node.id), 0.0))
                for node in sorted(
                    anchor_nodes,
                    key=lambda n: -anchor_belief.particles.get(str(n.id), 0.0),
                )
            ]
            if not semantic_ranking:
                return {"success": False, "actions": 0}

        dist_map: Dict[str, float] = {}
        if hasattr(env, "get_nav_distance"):
            for edge, _score in ranked:
                d = env.get_nav_distance(edge.dst)
                if d is not None:
                    dist_map[edge.dst] = d
            for anchor_id, _score in semantic_ranking:
                d = env.get_nav_distance(anchor_id)
                if d is not None:
                    dist_map[anchor_id] = d
        d_max = max(dist_map.values()) if dist_map else 1.0

        scored = []
        if ranked:
            for edge, memory_score in ranked:
                d_norm = (dist_map.get(edge.dst, 0.0) / d_max) if d_max > 0 else 0.0
                heuristic_score = alpha * memory_score - (1.0 - alpha) * d_norm
                scored.append((edge.dst, heuristic_score))
        else:
            for anchor_id, semantic_score in semantic_ranking:
                d_norm = (dist_map.get(anchor_id, 0.0) / d_max) if d_max > 0 else 0.0
                heuristic_score = alpha * semantic_score - (1.0 - alpha) * d_norm
                scored.append((anchor_id, heuristic_score))
        scored.sort(key=lambda item: (-item[1], item[0]))

        found_check = self._make_fresh_localization_check(obj_id)
        actions = 0
        for anchor_id, _score in scored:
            node = self.kg.get_node(anchor_id)
            subtype = node.attributes.get("subtype", "") if node else ""
            category = node.attributes.get("category", "") if node else ""
            if subtype == "room":
                env_action = {"action": f"WalkToRoom_{anchor_id}"}
            elif category in {"Refrigerator", "Drawer", "Cabinet", "Microwave", "Safe", "Fridge"}:
                env_action = {"action": "OpenObject", "object": anchor_id}
            else:
                env_action = {"action": "InspectObject", "object": anchor_id}
            obs = env.execute(env_action)
            self.kg.update(obs)
            actions += 1
            if found_check():
                return {"success": True, "actions": actions}

        return {"success": False, "actions": actions}

    def _make_fresh_localization_check(self, obj_id: str) -> Any:
        """Return a predicate that becomes true after a fresh observation this task."""
        baseline = {
            (edge.dst, edge.relation): edge.times_verified
            for edge in self.kg.get_edges(obj_id)
        }

        def _check() -> bool:
            for edge in self.kg.get_edges(obj_id):
                prev = baseline.get((edge.dst, edge.relation), 0)
                if edge.last_observed_task == self.kg._current_task and edge.times_verified > prev:
                    return True
            return False

        return _check

    def _search_rooms_for_category(self, category: str, env: Any) -> Optional[str]:
        """Walk rooms in LLM-ranked order until a node matching *category* appears in KG.

        Room navigation is sequential discovery, not a POMDP decision.
        Returns the node id of the best match (highest certainty), or None.
        """
        room_nodes, belief = self._build_room_belief(category)
        if not room_nodes:
            return None
        ranked = sorted(room_nodes, key=lambda n: -belief.particles.get(str(n.id), 0.0))
        max_rooms = min(self.max_inner_steps, len(ranked))
        for node in ranked[:max_rooms]:
            room_id = str(node.id)
            obs = env.execute({"action": f"WalkToRoom_{room_id}"})
            self.kg.update(obs)
            matches = self.kg.get_nodes_by_category(category)
            if matches:
                return max(matches, key=lambda n: n.certainty).id
        return None

    def _search_anchors_for_category(self, category: str, env: Any) -> Optional[str]:
        """Inspect anchors in prior order until a node matching *category* appears."""
        anchor_nodes, belief = self._build_anchor_belief(category)
        if not anchor_nodes:
            return None
        ranked = sorted(anchor_nodes, key=lambda n: -belief.particles.get(str(n.id), 0.0))
        max_anchors = min(self.max_inner_steps, len(ranked))
        for node in ranked[:max_anchors]:
            anchor_id = str(node.id)
            anchor_category = node.attributes.get("category", "")
            if anchor_category in {"Refrigerator", "Drawer", "Cabinet", "Microwave", "Safe", "Fridge"}:
                obs = env.execute({"action": "OpenObject", "object": anchor_id})
            else:
                obs = env.execute({"action": "InspectObject", "object": anchor_id})
            self.kg.update(obs)
            matches = self.kg.get_nodes_by_category(category)
            if matches:
                return max(matches, key=lambda n: n.certainty).id
        return None

    def _anchor_nodes(self) -> List[Any]:
        """Return all known non-room anchor nodes available in the current KG."""
        return [
            node for node in self.kg.get_all_nodes()
            if node.attributes.get("subtype") != "room"
            and node.attributes.get("category") in _ANCHOR_CATEGORIES
        ]

    def _room_type_for_anchor(self, anchor_id: str) -> str:
        current = anchor_id
        visited: set[str] = set()
        while current and current not in visited:
            visited.add(current)
            node = self.kg.get_node(current)
            if node is None:
                break
            if node.attributes.get("subtype") == "room":
                return str(node.attributes.get("room_type", current))
            edges = self.kg.get_edges(current)
            if not edges:
                break
            current = max(edges, key=lambda edge: edge.weight).dst
        return "UnknownRoom"

    def _build_anchor_belief(self, obj_category: str) -> Tuple[List[Any], BeliefState]:
        """Build an initial semantic prior over anchors for an object category."""
        anchor_nodes = self._anchor_nodes()
        if not anchor_nodes:
            return anchor_nodes, BeliefState(particles={})
        ranked = self._rank_anchors_by_llm(obj_category, anchor_nodes)
        rank_weight: Dict[str, float] = {}
        for rank, node in enumerate(ranked, start=1):
            rank_weight[str(node.id)] = 1.0 / rank
        total = sum(rank_weight.values())
        particles = {anchor_id: weight / total for anchor_id, weight in rank_weight.items()}
        return anchor_nodes, BeliefState(particles=particles)

    def _rank_anchors_by_llm(self, obj_category: str, anchor_nodes: List[Any]) -> List[Any]:
        """Use the LLM to rank anchors directly by likelihood of containing obj_category."""
        import random as _random

        if self.llm_client is None or not anchor_nodes:
            shuffled = list(anchor_nodes)
            _random.shuffle(shuffled)
            return shuffled

        anchor_payload = []
        for node in anchor_nodes:
            anchor_id = str(node.id)
            category = str(node.attributes.get("category", anchor_id))
            room_type = self._room_type_for_anchor(anchor_id)
            anchor_payload.append({
                "id": anchor_id,
                "anchor_type": category,
                "room_type": room_type,
                "kind": "container" if category in {"Refrigerator", "Drawer", "Cabinet", "Microwave", "Safe", "Fridge"} else "surface",
            })

        system_msg = (
            "You are a spatial reasoning assistant for a household robot. "
            "Rank candidate anchors by how likely they are to contain the target object category. "
            "Prefer anchors that are semantically plausible and use the room context. "
            "Respond ONLY with a valid JSON array of anchor ids."
        )
        user_msg = (
            f"Target object category: {obj_category}\n"
            f"Candidate anchors: {json.dumps(anchor_payload)}\n\n"
            "Return the anchor ids from most likely to least likely."
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
            )
            self.llm_call_count += 1
            raw = resp.choices[0].message.content.strip()
            import re as _re
            raw = _re.sub(r"<think>.*?</think>", "", raw, flags=_re.DOTALL).strip()
            match = _re.search(r"\[.*\]", raw, _re.DOTALL)
            raw = match.group(0) if match else raw
            ranked_ids: List[str] = json.loads(raw)
            by_id = {str(node.id): node for node in anchor_nodes}
            ordered: List[Any] = []
            seen: set[str] = set()
            for anchor_id in ranked_ids:
                node = by_id.get(str(anchor_id))
                if node is not None and str(node.id) not in seen:
                    ordered.append(node)
                    seen.add(str(node.id))
            for node in anchor_nodes:
                if str(node.id) not in seen:
                    ordered.append(node)
            return ordered
        except Exception as exc:
            logger.warning("_rank_anchors_by_llm failed (%s), using original order", exc)
            return anchor_nodes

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

        system_msg = (
            "You are a spatial reasoning assistant for a household robot. "
            "Your job is to rank rooms by how likely they are to contain a given object category. "
            "Use common sense about where objects are typically found in homes. "
            "Respond ONLY with a valid JSON array of room type strings — no explanation, no markdown."
        )
        user_msg = (
            f"Object to find: '{obj_category}'\n"
            f"Available rooms: {json.dumps(room_types)}\n\n"
            f"Example — if finding 'Mug' in ['Kitchen','Bedroom','Bathroom']:\n"
            f'["Kitchen","Bathroom","Bedroom"]\n\n'
            f"Now rank the available rooms for '{obj_category}' (most likely first):"
        )
        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
            )
            self.llm_call_count += 1
            raw = resp.choices[0].message.content.strip()
            # Strip <think>...</think> CoT blocks (gpt-5 / deepseek reasoning models)
            import re as _re
            raw = _re.sub(r"<think>.*?</think>", "", raw, flags=_re.DOTALL).strip()
            # Extract first JSON array if surrounded by markdown or prose
            m = _re.search(r"\[.*\]", raw, _re.DOTALL)
            raw = m.group(0) if m else raw
            ranked_types: List[str] = json.loads(raw)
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
                # HumanSchema / router constraints are keyed by relation type
                # ("on", "in", ...), not the free-form predicate label emitted
                # by the decomposer ("plate_on_table", ...).
                name=spec.relation,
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
