from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from kg_adapt.env.observation import Observation
from kg_adapt.kg.graph import KGEdge, KGNode, KnowledgeGraph

__all__ = ["AI2THOREnv"]

logger = logging.getLogger(__name__)

# Mapping from KG-ADAPT action names to EPoG ActionType names
_ROOM_CATEGORIES = {"room"}
_RECEPTACLE_CATEGORIES = {
    "CounterTop", "DiningTable", "Desk", "Sofa", "Faucet",
    "Shelf", "Cabinet", "Drawer", "Refrigerator", "Bathtub",
    "Bed", "Dresser", "SinkBasin", "GarbageCan", "Microwave",
    "StoveBurner", "CoffeeTable", "SideTable", "Ottoman",
    "LaundryHamper", "Safe", "Toilet",
}


def _node_type(category: str) -> str:
    """Map EPoG category string to KGNode type."""
    cat_lower = category.lower()
    if cat_lower == "room":
        return "location"
    if category in _RECEPTACLE_CATEGORIES:
        return "location"
    return "object"


def _epog_obs_to_kg_observation(epog_obs: Any) -> Observation:
    """Convert EPoG Observation to KG-ADAPT Observation.

    EPoG Observation has:
      - node_visible: dict[int, SceneNode]
      - edge_visible: dict[int, SceneEdge]  (keyed by child_id)
    KG-ADAPT Observation.state format: {"on": [(child_str, parent_str), ...], ...}
    """
    state: Dict[str, List] = {}
    for child_id, edge in epog_obs.edge_visible.items():
        rel = edge.relation_type  # "on", "in", "near", etc.
        src = str(child_id)
        dst = str(edge.parent_id)
        state.setdefault(rel, []).append((src, dst))

    metadata = {
        "room": str(epog_obs.room_node.id) if epog_obs.room_node else None,
        "closed_containers": [str(c) for c in epog_obs.closed_containers],
    }
    return Observation(success=True, state=state, metadata=metadata)


def _build_kg_from_state_graph(
    state_graph: Any,
    include_ids: Optional[set] = None,
) -> KnowledgeGraph:
    """Build a KnowledgeGraph from EPoG's SceneGraph.

    Parameters
    ----------
    state_graph : EPoG SceneGraph
    include_ids : optional set of int node IDs to include.
        If None, all non-virtual nodes are included (full KG).
        Pass ``set(state_graph.get_base_nodes_id())`` for partial KG
        containing only rooms and receptacles.
    """
    kg = KnowledgeGraph()
    for node_id, node in state_graph.node_dict.items():
        if node.is_virtual():
            continue
        if include_ids is not None and node_id not in include_ids:
            continue
        subtype = "room" if node.is_room() else (
            "receptacle" if node.category in _RECEPTACLE_CATEGORIES else "object"
        )
        kg_node = KGNode(
            id=str(node_id),
            type=_node_type(node.category),
            attributes={"category": node.category, "subtype": subtype},
            certainty=1.0,
        )
        kg.add_node(kg_node)
    for child_id, edge in state_graph.edge_dict.items():
        if child_id not in state_graph.node_dict:
            continue
        child_node = state_graph.node_dict[child_id]
        if child_node.is_virtual():
            continue
        if include_ids is not None and child_id not in include_ids:
            continue
        kg_edge = KGEdge(
            src=str(child_id),
            dst=str(edge.parent_id),
            relation=edge.relation_type,
            weight=1.0,
            source="observed",
        )
        kg.add_edge(kg_edge)
    return kg


class AI2THOREnv:
    """AI2-THOR environment backed by EPoG's ProcEnv.

    Parameters
    ----------
    file_dir : str
        Path to the task directory (e.g. "data/task/prepare_breakfast").
    scene_id : int
        Scene ID to load (must exist under file_dir/scene_<scene_id>/).
    """

    def __init__(self, file_dir: str, scene_id: int) -> None:
        self.file_dir = file_dir
        self.scene_id = scene_id
        self._proc_env: Optional[Any] = None
        self._initialized = False
        self.n_rooms_visited: int = 0  # incremented by _walk_to_room

    def _ensure_init(self) -> None:
        if not self._initialized:
            self.reset()

    def reset(self) -> Observation:
        """(Re)initialize ProcEnv and return the initial observation."""
        from epog.envs.proc_env import ProcEnv

        if self._proc_env is not None:
            try:
                self._proc_env.close()
            except Exception:
                pass

        logger.info("Loading ProcEnv scene_id=%d from %s", self.scene_id, self.file_dir)
        self._proc_env = ProcEnv(self.file_dir, self.scene_id)
        self._initialized = True
        self.n_rooms_visited = 0  # reset counter on scene reload
        epog_obs = self._proc_env.get_observations()
        return _epog_obs_to_kg_observation(epog_obs)

    def get_initial_kg(self) -> KnowledgeGraph:
        """Return a partial KnowledgeGraph: rooms + receptacles only.

        Mirrors EPoG's get_init_graph() — robot starts without knowing where
        task objects are, only the scene structure (rooms and furniture).
        Task objects discovered via WalkToRoom + observe actions.
        """
        self._ensure_init()
        sg = self._proc_env.state_graph
        base_ids = set(sg.get_base_nodes_id())
        return _build_kg_from_state_graph(sg, include_ids=base_ids)

    def get_full_kg(self) -> KnowledgeGraph:
        """Return a full KnowledgeGraph with all object locations known."""
        self._ensure_init()
        return _build_kg_from_state_graph(self._proc_env.state_graph)

    def execute(self, action: Dict[str, Any]) -> Observation:
        """Execute a KG-ADAPT action and return an observation.

        Supported action keys:
          {"action": "PickUp",       "object": obj_id_str}
          {"action": "MoveToObject", "object": obj_id_str}
          {"action": "LookAt",       "object": obj_id_str}
          {"action": "observe"}
          {"action": "AchieveGoal",  "goal": "on(child_id,parent_id)"}
          {"actions": ["achieve_on_62_54", ...]}   # PDDL plan format
        """
        self._ensure_init()

        # --- Batch PDDL plan format: {"actions": [...]} ---
        if "actions" in action:
            return self._execute_pddl_plan(action["actions"])

        action_name = action.get("action", "observe")

        # --- Room navigation: WalkToRoom_{room_id} ---
        if action_name.startswith("WalkToRoom_"):
            room_id_str = action_name[len("WalkToRoom_"):]
            try:
                return self._walk_to_room(int(room_id_str))
            except (ValueError, TypeError):
                logger.warning("execute: bad room id in '%s'", action_name)
                return Observation(success=False, state={})

        # --- High-level goal achievement ---
        if action_name == "AchieveGoal":
            goal_str = action.get("goal", "")
            return self._execute_goal_str(goal_str)

        if action_name == "observe":
            epog_obs = self._proc_env.get_observations()
            return _epog_obs_to_kg_observation(epog_obs)

        obj_id_str = action.get("object")
        if obj_id_str is None:
            logger.warning("execute: action '%s' missing 'object' key", action_name)
            return Observation(success=False, state={})

        try:
            obj_id = int(obj_id_str)
        except (ValueError, TypeError):
            logger.warning("execute: cannot convert object id '%s' to int", obj_id_str)
            return Observation(success=False, state={})

        from pog.planning.action import Action, ActionType

        sg = self._proc_env.state_graph

        if action_name == "PickUp":
            if obj_id not in sg.edge_dict:
                logger.warning("execute: PickUp target %d not in edge_dict", obj_id)
                return Observation(success=False, state={})
            parent_id = sg.edge_dict[obj_id].parent_id
            epog_action = Action(((parent_id, obj_id), None), action_type=ActionType.Pick)
            epog_obs, is_skip = self._proc_env.step(epog_action)
            return _epog_obs_to_kg_observation(epog_obs)

        if action_name in ("MoveToObject", "LookAt"):
            robot_id = sg.robot_node_id
            epog_action = Action(((robot_id, obj_id), (robot_id, obj_id)), action_type=ActionType.Walk)
            epog_obs, is_skip = self._proc_env.step(epog_action)
            return _epog_obs_to_kg_observation(epog_obs)

        # Fallback: just observe
        logger.warning("execute: unknown action '%s', returning observation", action_name)
        epog_obs = self._proc_env.get_observations()
        return _epog_obs_to_kg_observation(epog_obs)

    def _walk_to_room(self, room_id: int) -> "Observation":
        """Walk robot to room_id, open visible closed containers, return merged observation."""
        from pog.planning.action import Action, ActionType

        sg = self._proc_env.state_graph
        if room_id not in sg.node_dict:
            logger.warning("_walk_to_room: room %d not in node_dict", room_id)
            return Observation(success=False, state={})
        robot_id = sg.robot_node_id
        self._proc_env.step(
            Action(((robot_id, room_id), (robot_id, room_id)), action_type=ActionType.Walk)
        )
        self.n_rooms_visited += 1
        epog_obs = self._proc_env.get_observations()
        obs = _epog_obs_to_kg_observation(epog_obs)

        # Open all visible closed containers, then re-observe to see contents
        closed = list(epog_obs.closed_containers)
        if closed:
            logger.info("_walk_to_room: room %d has %d closed containers, opening", room_id, len(closed))
            for cid in closed:
                self._proc_env.step(
                    Action(((robot_id, cid), (robot_id, cid)), action_type=ActionType.Open)
                )
            epog_obs2 = self._proc_env.get_observations()
            obs2 = _epog_obs_to_kg_observation(epog_obs2)
            # Merge: combine both observations' state dicts
            for rel, pairs in obs2.state.items():
                for pair in pairs:
                    if pair not in obs.state.get(rel, []):
                        obs.state.setdefault(rel, []).append(pair)

        logger.info("_walk_to_room: room %d → %d visible edges", room_id, sum(len(v) for v in obs.state.values()))
        return obs

    def _execute_goal_str(self, goal_str: str) -> "Observation":
        """Parse 'on(child_id,parent_id)' and execute Walk+Pick+Walk+Place."""
        try:
            rel = goal_str.split("(")[0].strip()
            args = goal_str.split("(")[1].rstrip(")").split(",")
            child_id = int(args[0].strip())
            parent_id = int(args[1].strip())
        except (IndexError, ValueError):
            logger.warning("_execute_goal_str: cannot parse '%s'", goal_str)
            return Observation(success=False, state={}, metadata={"error": f"bad goal: {goal_str}"})
        return self._execute_goal_sequence(child_id, parent_id)

    def _execute_pddl_plan(self, plan_actions: List[str]) -> "Observation":
        """Execute a PDDL plan (list of 'achieve_on_62_54' strings).

        Parses each action name, extracts child/parent ids, and calls
        _execute_goal_sequence for each.  Returns the last observation.
        """
        last_obs = Observation(success=True, state={})
        for act_str in plan_actions:
            # Format: achieve_<rel>_<child>_<parent>
            # e.g. "achieve_on_62_54"
            parts = act_str.replace("achieve_", "").rsplit("_", 2)
            if len(parts) == 3:
                _rel, child_str, parent_str = parts
                try:
                    child_id = int(child_str)
                    parent_id = int(parent_str)
                    obs = self._execute_goal_sequence(child_id, parent_id)
                    last_obs = obs
                    if not obs.success:
                        return obs
                    continue
                except ValueError:
                    pass
            logger.warning("_execute_pddl_plan: cannot parse action '%s', skipping", act_str)
        return last_obs

    def _execute_goal_sequence(self, child_id: int, parent_id: int) -> "Observation":
        """Execute Walk→Pick→Walk→Place to achieve on(child_id, parent_id).

        Steps:
        1. Walk robot to child's current receptacle.
        2. Pick child from its current parent.
        3. Walk robot to target parent.
        4. Place child on target parent.
        Returns Observation with success reflecting whether goal was achieved.
        """
        from pog.planning.action import Action, ActionType

        sg = self._proc_env.state_graph

        # Check if child is already in robot's hand (picked up during POMCP inner loop)
        child_in_hand = (
            child_id not in sg.edge_dict
            and (sg.robot_root == child_id or sg.robot.has_node(child_id))
        )

        if not child_in_hand and child_id not in sg.edge_dict:
            logger.warning("_execute_goal_sequence: child %d not in edge_dict or robot hand", child_id)
            return Observation(success=False, state={},
                               metadata={"error": f"child {child_id} not in graph"})

        if not child_in_hand and sg.edge_dict[child_id].parent_id == parent_id:
            logger.info("_execute_goal_sequence: on(%d,%d) already satisfied", child_id, parent_id)
            epog_obs = self._proc_env.get_observations()
            return _epog_obs_to_kg_observation(epog_obs)

        if parent_id not in sg.node_dict:
            logger.warning("_execute_goal_sequence: parent %d not in node_dict", parent_id)
            return Observation(success=False, state={},
                               metadata={"error": f"parent {parent_id} not in graph"})

        if not child_in_hand:
            # Normal path: Walk → Pick
            current_parent = sg.edge_dict[child_id].parent_id
            robot_id = sg.robot_node_id
            self._proc_env.step(
                Action(((robot_id, child_id), (robot_id, child_id)), action_type=ActionType.Walk)
            )
            _, is_skip = self._proc_env.step(
                Action(((current_parent, child_id), None), action_type=ActionType.Pick)
            )
            if is_skip:
                logger.warning("_execute_goal_sequence: Pick(%d) skipped", child_id)
                return Observation(success=False, state={},
                                   metadata={"error": f"Pick({child_id}) skipped"})

        # Walk to target parent and Place
        robot_id = sg.robot_node_id
        self._proc_env.step(
            Action(((robot_id, parent_id), (robot_id, parent_id)), action_type=ActionType.Walk)
        )
        _, is_skip = self._proc_env.step(
            Action((None, (parent_id, child_id)), action_type=ActionType.Place)
        )
        if is_skip:
            logger.warning("_execute_goal_sequence: Place(%d on %d) skipped", child_id, parent_id)
            return Observation(success=False, state={},
                               metadata={"error": f"Place({child_id},{parent_id}) skipped"})

        # Verify goal was achieved
        achieved = (
            child_id in sg.edge_dict
            and sg.edge_dict[child_id].parent_id == parent_id
        )
        epog_obs = self._proc_env.get_observations()
        obs = _epog_obs_to_kg_observation(epog_obs)
        obs.success = achieved
        logger.info(
            "_execute_goal_sequence: on(%d,%d) %s",
            child_id, parent_id, "achieved" if achieved else "FAILED",
        )
        return obs

    def get_scene_graph(self) -> Dict[str, Any]:
        """Return the current state graph as a plain dict (nodes + edges)."""
        self._ensure_init()
        sg = self._proc_env.state_graph
        nodes = {
            str(nid): {"category": n.category, "is_virtual": n.is_virtual()}
            for nid, n in sg.node_dict.items()
        }
        edges = {
            str(cid): {"parent_id": str(e.parent_id), "relation": e.relation_type}
            for cid, e in sg.edge_dict.items()
        }
        return {"nodes": nodes, "edges": edges}

    def close(self) -> None:
        """Clean up resources."""
        if self._proc_env is not None:
            try:
                self._proc_env.close()
            except Exception:
                pass
            self._proc_env = None
        self._initialized = False
