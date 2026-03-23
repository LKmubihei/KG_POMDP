from __future__ import annotations

import time
from typing import Any, Callable, Dict

from kg_adapt.perception.observation_calibrator import ObservationCalibrator
from kg_adapt.planner.dynamic_pomdp_compiler import (
    CompiledPOMDP,
    DynamicPOMDPCompiler,
    SearchContext,
)
from kg_adapt.planner.dynamic_search_pomdp import DynamicSearchPOMDP
from kg_adapt.planner.pomdp_planner import BeliefState, POMDPPlanner
from kg_adapt.search.search_result import SearchResult

__all__ = ["DynamicSearchBackend"]

_REVISITABLE_SURFACE_CATEGORIES = {"CounterTop", "DiningTable"}


class DynamicSearchBackend:
    """Solve one anchor-level local MOMDP per object search episode.

    The hidden support set is compiled once for the target object. During the
    search episode, belief is updated online from observations while action
    costs (navigation distance, revisit count) are refreshed before each solve.
    Room navigation remains an execution detail handled by the environment, not
    a POMDP action.
    """

    def __init__(
        self,
        compiler: DynamicPOMDPCompiler,
        planner: POMDPPlanner,
        calibrator: ObservationCalibrator,
        n_simulations: int = 200,
        max_steps: int = 20,
    ) -> None:
        self.compiler = compiler
        self.planner = planner
        self.calibrator = calibrator
        self.n_simulations = n_simulations
        self.max_steps = max_steps

    def search(
        self,
        ctx: SearchContext,
        env: Any,
        kg: Any,
        found_check: Callable[[], bool],
    ) -> SearchResult:
        compiled = self.compiler.compile(kg, ctx, env)
        if not compiled.state_ids or not compiled.action_ids:
            return SearchResult(success=False)

        belief = BeliefState(particles=dict(compiled.initial_belief))
        trace = []
        total_plan_time = 0.0
        recompiles = 1
        actions_taken = 0
        visited_rooms: set = set(ctx.visited_room_ids)
        search_start_distance = (
            float(env.get_total_distance())
            if hasattr(env, "get_total_distance")
            else 0.0
        )

        while actions_taken < self.max_steps:
            if ctx.max_cumulative_distance_m is not None and hasattr(env, "get_total_distance"):
                traveled_m = float(env.get_total_distance()) - search_start_distance
                if traveled_m >= float(ctx.max_cumulative_distance_m):
                    trace.append({
                        "action": "stop_local_distance_budget",
                        "action_type": "distance_budget",
                        "compiled_level": "anchor",
                        "distance_m": round(traveled_m, 3),
                        "distance_budget_m": float(ctx.max_cumulative_distance_m),
                    })
                    break
            if not compiled.state_ids or not compiled.action_ids:
                break

            self._refresh_action_context(compiled=compiled, ctx=ctx, env=env)
            pomdp_env = DynamicSearchPOMDP(compiled, calibrator=self.calibrator)
            t0 = time.time()
            policy = self.planner.solve(
                belief,
                pomdp=pomdp_env,
                n_simulations=self.n_simulations,
            )
            total_plan_time += time.time() - t0

            action = policy(belief)
            action_spec = compiled.metadata.get("action_map", {}).get(action, {})
            action_type = action_spec.get("action_type", "inspect_anchor")

            # abort_local: planner decided residual uncertainty is unresolvable.
            if action_type == "abort_local":
                forced_action = self._force_non_abort_action(
                    compiled=compiled,
                    belief=belief,
                    actions_taken=actions_taken,
                )
                if forced_action is not None:
                    action = forced_action
                    action_spec = compiled.metadata.get("action_map", {}).get(action, {})
                    action_type = action_spec.get("action_type", "inspect_anchor")
                else:
                    trace.append({
                        "action": action,
                        "action_type": "abort_local",
                        "compiled_level": "anchor",
                    })
                    break

            if action_type == "abort_local":
                trace.append({
                    "action": action,
                    "action_type": "abort_local",
                    "compiled_level": "anchor",
                })
                break

            env_action = self.compiler.to_env_action(compiled, action)
            target_state_id = action_spec.get("state_id", "")

            try:
                obs = env.execute(env_action)
            except Exception as exc:
                trace.append(
                    {
                        "action": action,
                        "visited_state": target_state_id,
                        "compiled_level": "anchor",
                        "action_type": action_type,
                        "error": str(exc),
                        "distance_m": round(
                            float(env.get_total_distance()) - search_start_distance,
                            3,
                        ) if hasattr(env, "get_total_distance") else None,
                    }
                )
                actions_taken += 1
                if target_state_id:
                    ctx.anchor_miss_counts[target_state_id] = (
                        ctx.anchor_miss_counts.get(target_state_id, 0) + 1
                    )
                continue
            kg.update(obs)

            calibrated = self.calibrator.calibrate_target_scan(
                ctx.object_id,
                target_state_id,
                obs,
            )
            actions_taken += 1

            current_room_id = (
                env.get_current_room_id() if hasattr(env, "get_current_room_id") else None
            )
            if current_room_id:
                visited_rooms.add(current_room_id)
                ctx.current_room_id = current_room_id
                if current_room_id not in ctx.visited_room_ids:
                    ctx.visited_room_ids.append(current_room_id)

            ctx.open_container_ids = (
                sorted(env.get_open_containers())
                if hasattr(env, "get_open_containers")
                else []
            )

            if target_state_id:
                if target_state_id not in ctx.visited_anchor_ids:
                    ctx.visited_anchor_ids.append(target_state_id)
                ctx.anchor_visit_counts[target_state_id] = (
                    ctx.anchor_visit_counts.get(target_state_id, 0) + 1
                )

            trace.append(
                {
                    "action": action,
                    "visited_state": target_state_id,
                    "compiled_level": "anchor",
                    "action_type": action_type,
                    "obs_token": calibrated.obs_token,
                    "raw_confidence": round(calibrated.raw_confidence, 3),
                    "state_count": len(compiled.state_ids),
                    "distance_m": round(
                        float(env.get_total_distance()) - search_start_distance,
                        3,
                    ) if hasattr(env, "get_total_distance") else None,
                }
            )

            if found_check():
                best_edge, _best_score = kg.best_location(ctx.object_id)
                return SearchResult(
                    success=True,
                    localized_state=(
                        best_edge.dst if best_edge is not None else target_state_id
                    ),
                    n_actions=actions_taken,
                    n_recompiles=recompiles,
                    rooms_visited=len(visited_rooms),
                    plan_time_s=round(total_plan_time, 3),
                    final_belief=dict(belief.particles),
                    trace=trace,
                )

            belief = belief.update(
                action=action,
                observation={"obs": calibrated.obs_token},
                pomdp=pomdp_env,
            )

            # Write negative evidence back to KG.
            if action_type in {"inspect_anchor", "open_container"}:
                if calibrated.found:
                    if target_state_id:
                        ctx.anchor_miss_counts.pop(target_state_id, None)
                    if target_state_id in ctx.failed_anchor_ids:
                        ctx.failed_anchor_ids.remove(target_state_id)
                else:
                    if target_state_id:
                        node = kg.get_node(target_state_id)
                        category = ""
                        if node is not None:
                            category = str(node.attributes.get("category", ""))
                        ctx.anchor_miss_counts[target_state_id] = (
                            ctx.anchor_miss_counts.get(target_state_id, 0) + 1
                        )
                        miss_count = ctx.anchor_miss_counts[target_state_id]
                        prune_after = (
                            3 if category in _REVISITABLE_SURFACE_CATEGORIES else 2
                        )
                        if (
                            miss_count >= prune_after
                            and target_state_id not in ctx.failed_anchor_ids
                        ):
                            ctx.failed_anchor_ids.append(target_state_id)
                        relation = None
                        edges = kg.get_edges(ctx.object_id, dst=target_state_id)
                        if edges:
                            relation = edges[0].relation
                        if category in _REVISITABLE_SURFACE_CATEGORIES:
                            factor = 0.7
                        elif action_type == "open_container":
                            factor = 0.4
                        else:
                            factor = 0.6
                        kg.penalize_location(
                            ctx.object_id,
                            target_state_id,
                            relation=relation,
                            factor=factor,
                            reason=f"{action_type}_miss",
                        )

        return SearchResult(
            success=False,
            n_actions=actions_taken,
            n_recompiles=recompiles,
            rooms_visited=len(visited_rooms),
            plan_time_s=round(total_plan_time, 3),
            final_belief=dict(belief.particles),
            trace=trace,
        )

    def _force_non_abort_action(
        self,
        *,
        compiled: CompiledPOMDP,
        belief: BeliefState,
        actions_taken: int,
    ) -> str | None:
        min_actions_before_abort = 2
        if actions_taken >= min_actions_before_abort:
            return None

        action_map = compiled.metadata.get("action_map", {})
        non_abort_actions = [
            action_id
            for action_id in compiled.action_ids
            if action_map.get(action_id, {}).get("action_type") != "abort_local"
        ]
        if not non_abort_actions:
            return None

        def _score(action_id: str) -> tuple[float, float, float]:
            spec = action_map.get(action_id, {})
            state_id = spec.get("state_id", "")
            belief_mass = float(belief.particles.get(state_id, 0.0))
            p_detect = float(spec.get("p_detect", 0.0))
            nav_distance = float(spec.get("nav_distance_m", 0.0))
            revisit = float(spec.get("revisit_count", 0.0))
            utility = belief_mass * p_detect - 0.05 * revisit - 0.01 * nav_distance
            return (utility, belief_mass, -nav_distance)

        return max(non_abort_actions, key=_score)

    def _refresh_action_context(
        self,
        *,
        compiled: CompiledPOMDP,
        ctx: SearchContext,
        env: Any,
    ) -> None:
        action_map = compiled.metadata.get("action_map", {})
        non_abort_specs = []
        for action_id, spec in action_map.items():
            if spec.get("action_type") == "abort_local":
                continue
            state_id = str(spec.get("state_id", ""))
            spec["revisit_count"] = int(ctx.anchor_visit_counts.get(state_id, 0))
            nav_distance_m = 0.0
            if hasattr(env, "get_nav_distance") and state_id:
                distance_val = env.get_nav_distance(state_id)
                if distance_val is not None:
                    nav_distance_m = max(0.0, float(distance_val))
            spec["nav_distance_m"] = nav_distance_m
            non_abort_specs.append(spec)

        max_nav_distance = max(
            (float(spec.get("nav_distance_m", 0.0)) for spec in non_abort_specs),
            default=0.0,
        )
        for spec in non_abort_specs:
            dist_m = float(spec.get("nav_distance_m", 0.0))
            spec["nav_distance_norm"] = (dist_m / max_nav_distance) if max_nav_distance > 0.0 else 0.0
