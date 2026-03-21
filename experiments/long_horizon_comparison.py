"""Long-horizon task comparison: KG-ADAPT vs baselines on real EPoG scenes.

Four methods on the same scene(s), same task, same metrics:
  1. Oracle        — full KG (all object locations known); upper bound
  2. KG-ADAPT      — partial KG + adaptive D/U + LLM-ranked room search (ours)
  3. No-LLM        — partial KG + adaptive D/U + random room order (ablation)
  4. Partial-PDDL  — partial KG + all steps forced D; degrades to search on failure

Metrics per run:
  completed, outer_steps, rooms_visited, n_d_steps, n_u_steps, elapsed_s

Usage:
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/long_horizon_comparison.py \\
        [--task prepare_breakfast] [--scenes 4,69,134] [--data-dir data/task]

    # With real DeepSeek/OpenAI LLM:
    DEEPSEEK_API_KEY=sk-... DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \\
        experiments/long_horizon_comparison.py --real-llm
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Show agent-level INFO so room-search decisions are visible when debugging
logging.getLogger("kg_adapt.agent").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Semantic priors for mock LLM room ranking
# (mirrors llm_prior_comparison.py)
# ---------------------------------------------------------------------------

SEMANTIC_ORDER: Dict[str, List[str]] = {
    "Apple":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Bread":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Fork":         ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Plate":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Knife":        ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Cup":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Mug":          ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "Kettle":       ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"],
    "AlarmClock":   ["Bedroom", "Kitchen", "LivingRoom", "Bathroom"],
    "Book":         ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "Laptop":       ["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "Pencil":       ["Bedroom", "LivingRoom", "Kitchen", "Bathroom"],
    "RemoteControl":["LivingRoom", "Bedroom", "Kitchen", "Bathroom"],
    "SoapBottle":   ["Bathroom", "Kitchen", "Bedroom", "LivingRoom"],
    "Cloth":        ["Bathroom", "Bedroom", "Kitchen", "LivingRoom"],
}


def _make_semantic_mock_llm() -> Any:
    """Mock LLM that returns semantically-correct room rankings."""
    mock = MagicMock()

    def _create(**kwargs):
        content = kwargs["messages"][0]["content"] if kwargs.get("messages") else ""
        # Room-ranking call
        if "Rank these rooms" in content or "rank" in content.lower():
            obj_cat = "unknown"
            for line in content.split("\n"):
                if "'" in line and ("find" in line.lower() or "robot" in line.lower()):
                    parts = line.split("'")
                    if len(parts) >= 2:
                        obj_cat = parts[1]
                        break
            ranked = SEMANTIC_ORDER.get(obj_cat, [])
            # Extract available rooms from prompt and filter
            available: List[str] = []
            try:
                after = content.split("Available rooms:")[1].split("\n")[0].strip()
                available = json.loads(after)
            except Exception:
                pass
            if available:
                ordered = [r for r in ranked if r in available]
                remaining = [r for r in available if r not in ordered]
                ranked = ordered + remaining
            resp = MagicMock()
            resp.choices[0].message.content = json.dumps(ranked)
            return resp
        # Annotation call: mock LLM does NOT annotate certainty — only real LLM
        # should override the KG-edge heuristic labels. Return empty list so
        # LLMAnnotator skips all predicates (no fallback override).
        if "Predicates to annotate" in content:
            resp = MagicMock()
            resp.choices[0].message.content = "[]"
            return resp
        # Fallback
        resp = MagicMock()
        resp.choices[0].message.content = "[]"
        return resp

    mock.chat.completions.create.side_effect = _create
    return mock


# ---------------------------------------------------------------------------
# Task graph builders
# ---------------------------------------------------------------------------

def _extract_goal_relations(task_dir: str, scene_id: int) -> List[tuple]:
    """Diff start vs goal SceneGraph → list of (child_id, rel, parent_id)."""
    from epog.envs.graph import SceneGraph
    scene_sub = os.path.join(task_dir, f"scene_{scene_id}")
    with open(os.path.join(scene_sub, f"{scene_id}_scene.json")) as f:
        scene = json.load(f)
    start_g = SceneGraph("start", scene, scene_sub, file_name=f"{scene_id}_start.json")
    goal_g  = SceneGraph("goal",  scene, scene_sub, file_name=f"{scene_id}_goal.json")
    return [
        (cid, ge.relation_type, ge.parent_id)
        for cid, ge in goal_g.edge_dict.items()
        if cid in start_g.edge_dict and start_g.edge_dict[cid].parent_id != ge.parent_id
    ]


def _build_task_graph(relations: List[tuple], kg: Any,
                      force_label: Optional[str] = None) -> Any:
    """Build TaskGraph from goal-relation tuples.

    force_label: 'D' → all steps deterministic (Partial-PDDL baseline)
                 'U' → all steps uncertain (U-only baseline)
                 None → adaptive: D if child location known in KG, else U
    """
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag

    steps = []
    for i, (cid, rel, pid) in enumerate(relations):
        cid_s, pid_s = str(cid), str(pid)
        if force_label == "D":
            certainty = 1.0
            route_policy = "direct"
        elif force_label == "U":
            certainty = 0.0
            route_policy = "search"
        else:
            # KG-ADAPT / No-LLM: adaptive based on partial KG
            child_known = bool(kg.get_edges(cid_s)) if kg is not None else False
            certainty = 1.0 if child_known else 0.0
            route_policy = "auto"
        tag = PredicateTag(name=rel, certainty=certainty)
        steps.append(TaskStep(
            id=f"s{i}_{rel}_{cid_s}_{pid_s}",
            goal_conditions=[f"{rel}({cid_s},{pid_s})"],
            tag=tag,
            route_policy=route_policy,
        ))
    return TaskGraph(steps=steps)


def _build_schema() -> Any:
    from kg_adapt.tagger.human_schema import HumanSchema
    return HumanSchema(
        deterministic_candidates=["on", "in", "near"],
        always_uncertain=[],
        ontology={},
    )


# ---------------------------------------------------------------------------
# Per-method runner
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    method: str
    task: str
    scene_id: int
    completed: bool
    outer_steps: int
    rooms_visited: int
    distance_m: float
    n_d_steps: int
    n_u_steps: int
    n_goals: int
    elapsed_s: float
    llm_calls: int = 0
    plan_time_s: float = 0.0
    failed_steps: List[str] = field(default_factory=list)
    error: str = ""


def run_method(task_dir: str, scene_id: int, method: str,
               llm_client: Optional[Any] = None,
               llm_model: str = "gpt-5",
               partial_kg: bool = False) -> RunResult:
    """Run one method on one scene and return metrics.

    Methods
    -------
    "Oracle"       : full KG (all object locations known)
    "KG-ADAPT"     : partial KG + adaptive D/U + LLM room ranking
    "No-LLM"       : partial KG + adaptive D/U + random room order
    "Partial-PDDL" : partial KG + all steps forced D, no D→U fallback
    "D-only"       : full KG + all steps forced D, no D→U fallback
    "U-only"       : partial KG + all steps forced U (pure POMDP), no LLM
    """
    from kg_adapt.env.ai2thor_env import AI2THOREnv
    from kg_adapt.agent import KGAdaptAgent

    task = os.path.basename(task_dir)
    env = AI2THOREnv(file_dir=task_dir, scene_id=scene_id)
    try:
        env.reset()

        # Choose KG richness
        if method in ("Oracle", "D-only"):
            kg = env.get_full_kg()
        elif partial_kg and method in ("KG-ADAPT", "No-LLM", "Tagger-ADAPT"):
            # Partial KG: 50% of task objects have known locations → produces mixed D/U routing
            kg = env.get_partial_kg(known_fraction=0.5)
        else:
            # Empty KG: rooms + receptacles only, no task object locations known
            kg = env.get_initial_kg()

        # Extract goal relations
        relations = _extract_goal_relations(task_dir, scene_id)
        if not relations:
            return RunResult(method=method, task=task, scene_id=scene_id,
                             completed=False, outer_steps=0, rooms_visited=0,
                             n_d_steps=0, n_u_steps=0, n_goals=0, elapsed_s=0.0,
                             error="no goal relations")

        # Build task graph with appropriate labeling strategy
        if method in ("Oracle", "KG-ADAPT", "No-LLM"):
            task_graph = _build_task_graph(relations, kg, force_label=None)
        elif method == "Tagger-ADAPT":
            # Full 3-layer tagger ablation: start all U (certainty=0),
            # let annotate_task() use LLM to upgrade high-certainty steps to D.
            # This isolates the tagger's contribution vs child_known heuristic.
            task_graph = _build_task_graph(relations, kg, force_label=None)
            for step in task_graph.steps:
                step.tag.certainty = 0.0
        elif method in ("Partial-PDDL", "D-only"):
            task_graph = _build_task_graph(relations, kg, force_label="D")
        elif method == "U-only":
            task_graph = _build_task_graph(relations, kg, force_label="U")
        else:
            raise ValueError(f"Unknown method: {method}")

        # Choose LLM client per method
        # Oracle has full KG → all D-steps → no room search needed → no LLM
        if method in ("KG-ADAPT", "Tagger-ADAPT"):
            agent_llm = llm_client
        else:
            agent_llm = None

        # D→U fallback: disabled for pure-D and pure-U baselines
        allow_downgrade = method not in ("Partial-PDDL", "D-only", "U-only")

        agent = KGAdaptAgent(
            schema=_build_schema(),
            kg=kg,
            llm_client=agent_llm,
            llm_model=llm_model if agent_llm else "none",
            max_outer_steps=60,
            max_inner_steps=20,
            allow_d_to_u_downgrade=allow_downgrade,
        )

        # Wire 3-layer tagger BEFORE counting D/U steps so reported counts
        # reflect post-annotation routing decisions, not the initial heuristic.
        agent.annotate_task(task, task_graph)

        route_counts = agent.preview_routes(task_graph)
        n_d = route_counts["direct"]
        n_u = route_counts["search"]

        t0 = time.time()
        result = agent.run(task_graph, env)
        elapsed = round(time.time() - t0, 2)

        return RunResult(
            method=method,
            task=task,
            scene_id=scene_id,
            completed=result["completed"],
            outer_steps=result["outer_steps"],
            rooms_visited=env.n_rooms_visited,
            distance_m=round(env.get_total_distance(), 2) if hasattr(env, "get_total_distance") else 0.0,
            n_d_steps=n_d,
            n_u_steps=n_u,
            n_goals=len(relations),
            elapsed_s=elapsed,
            llm_calls=result.get("llm_calls", 0),
            plan_time_s=result.get("plan_time_s", 0.0),
            failed_steps=result.get("failed_steps", []),
        )

    except Exception as exc:
        logger.exception("run_method %s scene %d failed: %s", method, scene_id, exc)
        return RunResult(
            method=method, task=task, scene_id=scene_id,
            completed=False, outer_steps=0, rooms_visited=0,
            distance_m=0.0,
            n_d_steps=0, n_u_steps=0, n_goals=0, elapsed_s=0.0,
            error=str(exc),
        )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

METHODS = ["Oracle", "KG-ADAPT", "No-LLM", "U-only"]
ABLATION_METHODS = ["KG-ADAPT", "No-LLM", "Tagger-ADAPT"]


# ---------------------------------------------------------------------------
# EPoG baseline runner (monkey-patches ChatGPT to use our llm_client)
# ---------------------------------------------------------------------------

def _make_patched_chatgpt_class(llm_client: Any, llm_model: str):
    """Return a ChatGPT-compatible class that routes calls through llm_client."""
    class PatchedChatGPT:
        def __init__(self):
            pass

        def get_response_text(self, system_message, user_message, schema):
            kwargs = dict(
                model=llm_model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message},
                ],
            )
            if schema is not None:
                kwargs["response_format"] = {"type": "json_schema", "json_schema": schema}
            resp = llm_client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content

    return PatchedChatGPT


def _patch_epog_camera_observations(env: Any) -> None:
    """Monkey-patch ProcEnv.get_observations() to use real AI2-THOR camera visibility.

    EPoG's default get_observations() is a symbolic all-knowing query: it returns
    every object in the current room that is not inside a closed container.
    This is unrealistic — a real robot cannot see all objects from a single position.

    This patch replaces the observation with camera-based visibility:
    1. Teleport to room centre (nearest reachable grid node).
    2. Do a 360° scan (4 rotations × 3 pitches) collecting AI2-THOR visible objects.
    3. Filter node_visible to only camera-visible EPoG nodes.
    4. Rooms/receptacles (base nodes) are always visible (structural knowledge).

    The Observation dataclass structure is preserved so update_belief_graph() works.
    """
    import math as _math
    from epog.envs.proc_env import Observation as EPoGObservation
    from pog.graph.node import ContainmentState

    # Build AI2-THOR objectId → EPoG node_id map once
    def _build_ai2thor_map(sg):
        mapping = {}
        for nid, node in sg.node_dict.items():
            if node.is_virtual():
                continue
            si = node.semantic_info
            if not si:
                continue
            ai2thor_id = si.get("id") if isinstance(si, dict) else None
            if ai2thor_id:
                mapping[ai2thor_id] = nid
        return mapping

    # Base node ids (rooms + receptacles) — always structurally visible
    base_ids = set(env.state_graph.get_base_nodes_id())

    orig_get_observations = env.get_observations

    def _camera_get_observations():
        sg = env.state_graph
        controller = env.controller
        nav_map = env.nav_map

        # --- Symbolic part: get room + all candidate nodes ---
        character_id = sg.robot_node_id
        cur_room_id = sg.get_parent_room_id(character_id)
        cur_room = sg.node_dict[cur_room_id]
        nodes_id = sg.get_subgraph(cur_room_id)

        # --- Physical scan: collect AI2-THOR visible objectIds ---
        room_node = sg.node_dict[cur_room_id]
        room_si = room_node.semantic_info or {}
        room_pos = room_si.get("position", {}) if isinstance(room_si, dict) else {}
        room_x = float(room_pos.get("x", 0.0))
        room_z = float(room_pos.get("z", 0.0))
        scan_pos = nav_map.find_nearest_node(room_x, room_z)
        agent_y = controller.last_event.metadata["agent"]["position"]["y"]

        visible_ai2thor_ids = set()

        def _collect(event):
            visible_ai2thor_ids.update(
                obj["objectId"] for obj in event.metadata["objects"]
                if obj.get("visible")
            )

        tp = controller.step(
            "TeleportFull",
            position={"x": scan_pos[0], "y": agent_y, "z": scan_pos[1]},
            rotation={"x": 0.0, "y": 0.0, "z": 0.0},
            horizon=0.0, standing=True,
        )
        if tp.metadata.get("lastActionSuccess", False):
            for _ in range(4):
                _collect(controller.step("Pass"))
                _collect(controller.step("LookUp", degrees=30))
                _collect(controller.step("LookDown", degrees=60))
                controller.step("LookUp", degrees=30)
                controller.step("RotateRight", degrees=90)

        ai2thor_map = _build_ai2thor_map(sg)
        visible_epog_ids = {ai2thor_map[aid] for aid in visible_ai2thor_ids if aid in ai2thor_map}

        # --- Build filtered node_visible ---
        node_visible = {cur_room_id: cur_room}
        closed_containers = set()
        for node_id in nodes_id:
            node = sg.node_dict[node_id]
            # Base nodes (rooms, receptacles) always visible
            if node_id in base_ids:
                if node.state == ContainmentState.Closed:
                    closed_containers.add(node_id)
                node_visible[node_id] = node
                continue
            # Task objects: only if camera-visible AND not in closed container
            parent_node = sg.get_parent_receptacle(node_id)
            if (parent_node.id != node_id
                    and parent_node.state == ContainmentState.Closed):
                continue
            if node_id in visible_epog_ids:
                node_visible[node_id] = node

        edge_visible = {}
        for edge in sg.edge_dict.values():
            if edge.child_id in node_visible and edge.parent_id in node_visible:
                edge_visible[edge.child_id] = edge

        return EPoGObservation(cur_room, node_visible, edge_visible, list(closed_containers))

    env.get_observations = _camera_get_observations


def run_epog_baseline(task_dir: str, scene_id: int,
                      method: str = "EPoG-LLM",
                      llm_client: Optional[Any] = None,
                      llm_model: str = "gpt-5") -> RunResult:
    """Run EPoG's own main_loop() as an external baseline.

    method="EPoG-LLM":    global_agent='llm', monkey-patches ChatGPT.
    method="EPoG-Expert": global_agent='expert', no LLM needed.
    local_agent is always 'expert' (rule-based replanner).
    """
    import epog.utils.gpt_helper as _gpt_mod
    from epog.algorithm.epog.EPoG import EPoG
    from epog.envs.proc_env import ProcEnv

    task = os.path.basename(task_dir)
    orig_chatgpt = _gpt_mod.ChatGPT
    use_llm = (method == "EPoG-LLM") and (llm_client is not None)

    try:
        # For EPoG-Expert: patch ChatGPT.__init__ to no-op so Planner() doesn't
        # raise on missing OPENAI_API_KEY (expert mode never calls LLM methods).
        if not use_llm:
            import epog.utils.gpt_helper as _gpt_mod2
            _orig_init = _gpt_mod2.ChatGPT.__init__
            _gpt_mod2.ChatGPT.__init__ = lambda self: None

        # Monkey-patch ChatGPT only for EPoG-LLM
        if use_llm:
            patched = _make_patched_chatgpt_class(llm_client, llm_model)
            _gpt_mod.ChatGPT = patched
            import epog.algorithm.llm_prompt.object_room_location as _orl
            import epog.algorithm.llm_prompt.object_receptacle_location as _orecp
            import epog.algorithm.epog.planner_dynamic as _planner_mod
            _orl.ChatGPT = patched
            _orecp.ChatGPT = patched
            _planner_mod.ChatGPT = patched

            # Also patch the two high-level functions directly to avoid pydantic schema issues
            def _patched_get_most_likely_room(object_category, room_list):
                resp = llm_client.chat.completions.create(
                    model=llm_model,
                    messages=[
                        {"role": "system", "content": "You are a household robot. Reply with ONLY the room name, nothing else."},
                        {"role": "user", "content": f"Which room is most likely to contain a {object_category}? Options: {room_list}. Reply with only the room name."},
                    ],
                )
                answer = resp.choices[0].message.content.strip().strip('"').strip("'")
                # Match to closest option
                for r in room_list:
                    if r.lower() in answer.lower() or answer.lower() in r.lower():
                        return r
                return room_list[0]

            def _patched_get_most_likely_receptacle(object_category, room, receptcle):
                resp = llm_client.chat.completions.create(
                    model=llm_model,
                    messages=[
                        {"role": "system", "content": "You are a household robot. Reply with ONLY the receptacle name, nothing else."},
                        {"role": "user", "content": f"In a {room}, which receptacle most likely contains a {object_category}? Options: {receptcle}. Reply with only the receptacle name."},
                    ],
                )
                answer = resp.choices[0].message.content.strip().strip('"').strip("'")
                for r in receptcle:
                    if r.lower() in answer.lower() or answer.lower() in r.lower():
                        return r
                return receptcle[0]

            _orl.get_most_likely_room = _patched_get_most_likely_room
            _orecp.get_most_likely_receptacle = _patched_get_most_likely_receptacle
            import epog.algorithm.llm_prompt as _llm_prompt_pkg
            _llm_prompt_pkg.get_most_likely_room = _patched_get_most_likely_room
            _llm_prompt_pkg.get_most_likely_receptacle = _patched_get_most_likely_receptacle
            _planner_mod.get_most_likely_room = _patched_get_most_likely_room
            _planner_mod.get_most_likely_receptacle = _patched_get_most_likely_receptacle

        env = ProcEnv(task_dir, scene_id)
        try:
            epog = EPoG(env, global_agent="llm" if use_llm else "expert",
                        local_agent="expert", path_opt=False)

            t0 = time.time()
            epog.main_loop()
            elapsed = round(time.time() - t0, 2)

            metrics = epog.eval()
            rooms_visited = sum(1 for v in epog.room_visited.values() if v)
        finally:
            env.close()

        return RunResult(
            method=method,
            task=task,
            scene_id=scene_id,
            completed=metrics.success,
            outer_steps=metrics.action_seq_len,
            rooms_visited=rooms_visited,
            distance_m=round(metrics.moving_cost, 2),
            n_d_steps=0,
            n_u_steps=0,
            n_goals=0,
            elapsed_s=elapsed,
        )

    except Exception as exc:
        logger.exception("run_epog_baseline scene %d failed: %s", scene_id, exc)
        return RunResult(
            method=method, task=task, scene_id=scene_id,
            completed=False, outer_steps=0, rooms_visited=0,
            distance_m=0.0, n_d_steps=0, n_u_steps=0, n_goals=0,
            elapsed_s=0.0, error=str(exc),
        )
    finally:
        _gpt_mod.ChatGPT = orig_chatgpt
        # Restore ChatGPT.__init__ if it was patched for expert mode
        if not use_llm:
            try:
                import epog.utils.gpt_helper as _gpt_mod2
                _gpt_mod2.ChatGPT.__init__ = _orig_init
            except Exception:
                pass
        try:
            import epog.algorithm.llm_prompt.object_room_location as _orl
            import epog.algorithm.llm_prompt.object_receptacle_location as _orecp
            import epog.algorithm.epog.planner_dynamic as _planner_mod
            import epog.algorithm.llm_prompt as _llm_prompt_pkg
            from epog.algorithm.llm_prompt.object_room_location import get_most_likely_room as _orig_room
            from epog.algorithm.llm_prompt.object_receptacle_location import get_most_likely_receptacle as _orig_recep
            _orl.ChatGPT = orig_chatgpt
            _orecp.ChatGPT = orig_chatgpt
            _planner_mod.ChatGPT = orig_chatgpt
            _orl.get_most_likely_room = _orig_room
            _orecp.get_most_likely_receptacle = _orig_recep
            _llm_prompt_pkg.get_most_likely_room = _orig_room
            _llm_prompt_pkg.get_most_likely_receptacle = _orig_recep
            _planner_mod.get_most_likely_room = _orig_room
            _planner_mod.get_most_likely_receptacle = _orig_recep
        except Exception:
            pass


def _print_per_scene_table(results: List[RunResult], task: str, scene_ids: List[int]) -> None:
    """Print a table showing all methods × all scenes."""
    print(f"\n{'='*80}")
    print(f"  Task: {task}  |  Scenes: {scene_ids}")
    print(f"{'='*80}")
    print(f"{'Method':<16} {'Scene':>6}  {'Done':>5}  {'Goals':>6}  "
          f"{'D/U':>5}  {'OuterSteps':>11}  {'RoomsVisited':>13}  {'Dist(m)':>8}  {'Time(s)':>8}")
    print("-" * 90)

    _all_methods = METHODS + [m for m in ABLATION_METHODS if m not in METHODS]
    active = [m for m in _all_methods if any(r.method == m for r in results)]
    by_method: Dict[str, List[RunResult]] = {m: [] for m in active}
    for r in results:
        by_method[r.method].append(r)

    for method in active:
        mrs = sorted(by_method[method], key=lambda r: r.scene_id)
        for r in mrs:
            du = f"{r.n_d_steps}/{r.n_u_steps}"
            done = "✓" if r.completed else "✗"
            err = f"  [{r.error[:30]}]" if r.error else ""
            print(f"{method:<16} {r.scene_id:>6}  {done:>5}  {r.n_goals:>6}  "
                  f"{du:>5}  {r.outer_steps:>11}  {r.rooms_visited:>13}  {r.distance_m:>8.1f}  {r.elapsed_s:>8}{err}")
        if by_method[method]:
            print()


def _print_summary_table(results: List[RunResult]) -> None:
    """Print per-method averages across all scenes."""
    from collections import defaultdict
    stats: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        stats[r.method]["completed"].append(float(r.completed))
        stats[r.method]["outer_steps"].append(r.outer_steps)
        stats[r.method]["rooms_visited"].append(r.rooms_visited)
        stats[r.method]["distance_m"].append(r.distance_m)
        stats[r.method]["elapsed_s"].append(r.elapsed_s)
        stats[r.method]["llm_calls"].append(r.llm_calls)
        stats[r.method]["plan_time_s"].append(r.plan_time_s)

    print(f"\n{'='*100}")
    print("  Aggregated over all scenes")
    print(f"{'='*100}")
    print(f"{'Method':<16}  {'SR%':>5}  {'AvgSteps':>9}  {'AvgRooms':>9}  {'AvgDist(m)':>11}  {'AvgTime(s)':>11}  {'LLMCalls':>9}  {'PlanTime(s)':>12}")
    print("-" * 100)
    _all_methods = METHODS + [m for m in ABLATION_METHODS if m not in METHODS]
    active = [m for m in _all_methods if m in stats]
    for method in active:
        s = stats.get(method, {})
        if not s:
            continue
        sr = sum(s["completed"]) / len(s["completed"]) * 100
        steps = sum(s["outer_steps"]) / len(s["outer_steps"])
        rooms = sum(s["rooms_visited"]) / len(s["rooms_visited"])
        avg_dist = sum(s["distance_m"]) / len(s["distance_m"])
        t = sum(s["elapsed_s"]) / len(s["elapsed_s"])
        llm = sum(s["llm_calls"]) / len(s["llm_calls"])
        pt = sum(s["plan_time_s"]) / len(s["plan_time_s"])
        print(f"{method:<16}  {sr:>4.0f}%  {steps:>9.1f}  {rooms:>9.1f}  {avg_dist:>11.1f}  {t:>11.2f}  {llm:>9.1f}  {pt:>12.3f}")
    print("=" * 100)

    # Delta vs No-LLM baseline (ablation context only)
    if "KG-ADAPT" in stats and "No-LLM" in stats:
        dist_saved = sum(stats["No-LLM"]["distance_m"]) - sum(stats["KG-ADAPT"]["distance_m"])
        llm_overhead = (
            sum(stats["KG-ADAPT"]["llm_calls"]) / len(stats["KG-ADAPT"]["llm_calls"])
            - sum(stats["No-LLM"]["llm_calls"]) / len(stats["No-LLM"]["llm_calls"])
        )
        print(f"\n  KG-ADAPT vs No-LLM: total dist saved = {dist_saved:+.1f}m, "
              f"extra LLM calls = {llm_overhead:+.1f}")


def _print_bootstrap_ci(results: List[RunResult], n_boot: int = 2000, alpha: float = 0.05) -> None:
    """Print 95% bootstrap confidence intervals for SR% and AvgRooms per method."""
    import random
    from collections import defaultdict

    stats: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        stats[r.method]["sr"].append(float(r.completed))
        stats[r.method]["rooms"].append(r.rooms_visited)

    print(f"\n{'='*80}")
    print("  95% Bootstrap Confidence Intervals (n_boot={})".format(n_boot))
    print(f"{'='*80}")
    print(f"{'Method':<16}  {'SR% (mean)':>12}  {'SR% 95% CI':>18}  {'Rooms (mean)':>13}  {'Rooms 95% CI':>18}")
    print("-" * 80)

    _all_methods = METHODS + [m for m in ABLATION_METHODS if m not in METHODS]
    active = [m for m in _all_methods if m in stats]
    for method in active:
        sr_vals = stats[method]["sr"]
        room_vals = stats[method]["rooms"]
        n = len(sr_vals)

        # Bootstrap
        sr_boots, room_boots = [], []
        for _ in range(n_boot):
            idx = [random.randint(0, n - 1) for _ in range(n)]
            sr_boots.append(sum(sr_vals[i] for i in idx) / n * 100)
            room_boots.append(sum(room_vals[i] for i in idx) / n)

        sr_boots.sort()
        room_boots.sort()
        lo, hi = int(n_boot * alpha / 2), int(n_boot * (1 - alpha / 2))
        sr_mean = sum(sr_vals) / n * 100
        room_mean = sum(room_vals) / n

        print(f"{method:<16}  {sr_mean:>11.1f}%  "
              f"[{sr_boots[lo]:>6.1f}%, {sr_boots[hi]:>6.1f}%]  "
              f"{room_mean:>12.2f}  "
              f"[{room_boots[lo]:>6.2f}, {room_boots[hi]:>6.2f}]")
    print("=" * 80)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Long-horizon comparison: KG-ADAPT vs baselines on EPoG scenes"
    )
    parser.add_argument("--task", default="prepare_breakfast")
    parser.add_argument("--scenes", default="4,69,134",
                        help="Comma-separated scene IDs (default: 4,69,134)")
    parser.add_argument("--data-dir", default="data/task")
    parser.add_argument("--real-llm", action="store_true",
                        help="Use real DeepSeek API (DEEPSEEK_API_KEY env var required)")
    parser.add_argument("--seeds", default="1",
                        help="Comma-separated random seeds for stochastic planning (default: 1)")
    parser.add_argument("--ci", action="store_true",
                        help="Compute 95%% bootstrap confidence intervals (requires n_seeds >= 3)")
    parser.add_argument("--methods", default="",
                        help="Comma-separated methods to run (overrides --ablation)")
    parser.add_argument("--ablation", action="store_true",
                        help="Run ablation methods (KG-ADAPT, No-LLM) instead of main table")
    parser.add_argument("--partial-kg", action="store_true",
                        help="Use partial KG (50%% known) for KG-ADAPT/No-LLM to produce mixed D/U routing")
    args = parser.parse_args()

    scene_ids = [int(s.strip()) for s in args.scenes.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    if args.methods:
        methods = [m.strip() for m in args.methods.split(",")]
    elif args.ablation:
        methods = list(ABLATION_METHODS)
    else:
        methods = list(METHODS)
    task_dir = os.path.join(args.data_dir, args.task)

    if not os.path.isdir(task_dir):
        print(f"ERROR: task directory not found: {task_dir}", file=sys.stderr)
        print("Generate data first:", file=sys.stderr)
        print(f"  cd epog-main && DISPLAY=:0 PYTHONPATH=../src:. "
              f"../.venv/bin/python -c \"from epog.data_gen.task_proc_scene import ProcTask; "
              f"ProcTask().gen_task_by_name('{args.task}', num_scene=5, "
              f"save_path='../data/task')\"", file=sys.stderr)
        sys.exit(1)

    # Build LLM client
    llm_model = "gpt-5"
    if args.real_llm:
        from openai import OpenAI
        base_url = os.environ.get("OPENAI_BASE_URL", "https://toapis.com/v1")
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: set DEEPSEEK_API_KEY or OPENAI_API_KEY env var for --real-llm", file=sys.stderr)
            sys.exit(1)
        llm_client = OpenAI(api_key=api_key, base_url=base_url)
        llm_model = "gpt-5"
        llm_label = f"Real LLM ({base_url})"
    else:
        llm_client = _make_semantic_mock_llm()
        llm_label = "Mock semantic LLM"

    print(f"\nLong-horizon comparison")
    print(f"  Task:    {args.task}")
    print(f"  Scenes:  {scene_ids}")
    print(f"  Methods: {methods}")
    print(f"  Seeds:   {seeds}")
    print(f"  LLM:     {llm_label}")
    print()

    all_results: List[RunResult] = []
    import random as _random
    try:
        import numpy as _np
        _has_np = True
    except ImportError:
        _has_np = False

    # Stable method→int mapping (alphabetical order, process-independent)
    _method_idx = {m: i for i, m in enumerate(sorted(set(methods)))}

    for seed in seeds:
        for scene_id in scene_ids:
            for method in methods:
                # Reset RNG per (seed, scene, method) — stable across Python processes
                _rng_seed = seed * 100003 + scene_id * 997 + _method_idx[method] * 31
                _random.seed(_rng_seed)
                if _has_np:
                    try:
                        _np.random.seed(_rng_seed)
                    except Exception:
                        pass
                print(f"  [seed={seed}] {method:16s} scene {scene_id} ... ", end="", flush=True)
                if method in ("EPoG-LLM", "EPoG-Expert"):
                    r = run_epog_baseline(task_dir, scene_id, method=method,
                                          llm_client=llm_client, llm_model=llm_model)
                else:
                    r = run_method(task_dir, scene_id, method, llm_client=llm_client,
                                   llm_model=llm_model,
                                   partial_kg=getattr(args, "partial_kg", False))
                r._seed = seed  # attach true seed for artifact
                status = "✓" if r.completed else f"✗ {r.error[:40]}" if r.error else "✗"
                print(f"{status}  rooms={r.rooms_visited}  steps={r.outer_steps}  "
                      f"d={r.n_d_steps}/u={r.n_u_steps}  time={r.elapsed_s}s")
                all_results.append(r)

    _print_per_scene_table(all_results, args.task, scene_ids)
    _print_summary_table(all_results)

    if args.ci and len(seeds) >= 3:
        _print_bootstrap_ci(all_results)

    # Archive raw results as JSON artifact
    import datetime
    os.makedirs("temp", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    artifact_path = f"temp/results_{args.task}_{ts}.json"
    artifact = {
        "task": args.task,
        "scenes": scene_ids,
        "seeds": seeds,
        "methods": methods,
        "llm": llm_label,
        "timestamp": ts,
        "results": [
            {
                "method": r.method, "task": r.task, "scene_id": r.scene_id,
                "seed": getattr(r, "_seed", 1),
                "completed": r.completed, "outer_steps": r.outer_steps,
                "rooms_visited": r.rooms_visited, "distance_m": r.distance_m,
                "n_d_steps": r.n_d_steps, "n_u_steps": r.n_u_steps,
                "n_goals": r.n_goals, "elapsed_s": r.elapsed_s,
                "llm_calls": r.llm_calls, "failed_steps": r.failed_steps,
                "error": r.error,
            }
            for r in all_results
        ],
    }
    with open(artifact_path, "w") as f:
        json.dump(artifact, f, indent=2)
    print(f"\n  Raw results saved → {artifact_path}")


if __name__ == "__main__":
    main()
