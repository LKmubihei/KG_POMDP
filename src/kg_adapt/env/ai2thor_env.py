from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

from kg_adapt.env.observation import Observation
from kg_adapt.kg.graph import KGEdge, KGNode, KnowledgeGraph

__all__ = ["AI2THOREnv"]

logger = logging.getLogger(__name__)

# Mapping from KG-ADAPT action names to EPoG ActionType names
_ROOM_CATEGORIES = {"room"}
_OPENABLE_CATEGORIES = {
    "Refrigerator", "Drawer", "Cabinet", "Microwave", "Safe", "Fridge",
}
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
        attrs: Dict[str, Any] = {"category": node.category, "subtype": subtype}
        if node.is_room():
            try:
                attrs["room_type"] = node.room_type  # e.g. "Kitchen", "Bedroom"
            except (AttributeError, KeyError):
                pass
        kg_node = KGNode(
            id=str(node_id),
            type=_node_type(node.category),
            attributes=attrs,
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

    def __init__(self, file_dir: str, scene_id: int,
                 n_scan_positions: int = 16,
                 scan_radius: float = 4.0) -> None:
        self.file_dir = file_dir
        self.scene_id = scene_id
        self._proc_env: Optional[Any] = None
        self._initialized = False
        self.n_rooms_visited: int = 0
        self._current_room_id: Optional[str] = None
        self._open_containers: set = set()
        self.total_distance_traveled: float = 0.0  # cumulative metres navigated
        # Multi-position scan parameters
        self.n_scan_positions = n_scan_positions   # positions per room visit
        self.scan_radius = scan_radius             # max distance from room center (m)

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
        self.n_rooms_visited = 0
        self._open_containers = set()
        self.total_distance_traveled = 0.0
        # Detect robot's starting room from scene graph
        sg = self._proc_env.state_graph
        robot_id = sg.robot_node_id
        if robot_id in sg.edge_dict:
            self._current_room_id = str(sg.edge_dict[robot_id].parent_id)
        else:
            self._current_room_id = None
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

    def execute(self, action: Dict[str, Any], kg: Any = None) -> Observation:
        """Execute a KG-ADAPT action and return an observation.

        Supported action keys:
          {"action": "PickUp",       "object": obj_id_str}
          {"action": "MoveToObject", "object": obj_id_str}
          {"action": "LookAt",       "object": obj_id_str}
          {"action": "observe"}
          {"action": "AchieveGoal",  "goal": "on(child_id,parent_id)"}
          {"actions": ["achieve_on_62_54", ...]}   # PDDL plan format

        kg: optional KnowledgeGraph. When provided, AchieveGoal and PDDL plan
            execution will fail if the child object's location is not known in
            the KG (prevents hidden-state assistance to D-steps).
        """
        self._ensure_init()

        # --- Batch PDDL plan format: {"actions": [...]} ---
        if "actions" in action:
            return self._execute_pddl_plan(action["actions"], kg=kg)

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
            return self._execute_goal_str(goal_str, kg=kg)

        if action_name == "observe":
            epog_obs = self._proc_env.get_observations()
            return _epog_obs_to_kg_observation(epog_obs)

        obj_id_str = action.get("object")
        if obj_id_str is None:
            logger.warning("execute: action '%s' missing 'object' key", action_name)
            return Observation(success=False, state={})

        if action_name == "OpenObject":
            return self._open_container(obj_id_str)

        if action_name == "CloseObject":
            return self._close_container(obj_id_str)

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
        """Walk robot to room_id and perform a 360° camera scan for visibility.

        Two-phase approach:
        1. Logical walk: EPoG scene-graph update (robot_node_id → room)
        2. Physical teleport: move the AI2THOR agent to the nearest reachable
           grid position to the room center, then execute a 360° rotation scan.

        Only CAMERA-VISIBLE objects (ai2thor obj['visible']) enter the KG.
        Containers are NOT opened; contents stay unknown until opened explicitly.

        Scan pattern per rotation step (0°, 90°, 180°, 270°):
            Pass (horizontal) → LookUp 30° → LookDown 60° → LookUp 30° (restore)
        """
        from pog.planning.action import Action, ActionType

        sg = self._proc_env.state_graph
        if room_id not in sg.node_dict:
            logger.warning("_walk_to_room: room %d not in node_dict", room_id)
            return Observation(success=False, state={})
        robot_id = sg.robot_node_id

        # --- Phase 1: logical walk (scene-graph update) ---
        self._proc_env.step(
            Action(((robot_id, room_id), (robot_id, room_id)), action_type=ActionType.Walk)
        )
        self.n_rooms_visited += 1
        self._current_room_id = str(room_id)

        # --- Phase 2: pick scan positions via farthest-point sampling ---
        controller = self._proc_env.controller
        room_node = sg.node_dict[room_id]
        room_si = room_node.semantic_info or {}
        room_pos = room_si.get("position", {}) if isinstance(room_si, dict) else {}
        room_x = float(room_pos.get("x", 0.0))
        room_z = float(room_pos.get("z", 0.0))

        nav_map = self._proc_env.nav_map
        scan_positions = self._sample_scan_positions(room_x, room_z)

        # --- Phase 3: multi-position 360° camera scan ---
        ai2thor_to_epog = self._build_ai2thor_to_epog_map()
        visible_ai2thor_ids: set = set()
        agent_y = controller.last_event.metadata["agent"]["position"]["y"]

        def _collect_visible(event: Any) -> None:
            visible_ai2thor_ids.update(
                obj["objectId"]
                for obj in event.metadata["objects"]
                if obj.get("visible")
            )

        n_successful = 0
        prev_pos = controller.last_event.metadata["agent"]["position"]
        for nav_x, nav_z in scan_positions:
            tp_event = controller.step(
                "TeleportFull",
                position={"x": nav_x, "y": agent_y, "z": nav_z},
                rotation={"x": 0.0, "y": 0.0, "z": 0.0},
                horizon=0.0,
                standing=True,
            )
            if not tp_event.metadata.get("lastActionSuccess", False):
                logger.debug(
                    "_walk_to_room: TeleportFull to (%.2f,%.2f) failed, skipping",
                    nav_x, nav_z,
                )
                continue
            # Accumulate Euclidean distance traveled
            dx = nav_x - prev_pos["x"]
            dz = nav_z - prev_pos["z"]
            self.total_distance_traveled += math.sqrt(dx * dx + dz * dz)
            prev_pos = {"x": nav_x, "z": nav_z}
            n_successful += 1
            for _ in range(4):
                _collect_visible(controller.step("Pass"))
                _collect_visible(controller.step("LookUp", degrees=30))
                _collect_visible(controller.step("LookDown", degrees=60))
                controller.step("LookUp", degrees=30)    # restore horizon
                controller.step("RotateRight", degrees=90)

        if n_successful == 0:
            logger.warning(
                "_walk_to_room: all %d TeleportFull attempts failed for room %d",
                len(scan_positions), room_id,
            )

        # Map visible AI2THOR IDs → EPoG node IDs
        visible_epog_ids = {
            ai2thor_to_epog[aid]
            for aid in visible_ai2thor_ids
            if aid in ai2thor_to_epog
        }

        # --- Open containers in this room via real AI2THOR OpenObject ---
        # Robot must physically walk to each container; contents revealed only
        # after successful OpenObject (camera-independent but physically grounded).
        epog_to_ai2thor = {v: k for k, v in ai2thor_to_epog.items()}
        for container_id, container_edge in list(sg.edge_dict.items()):
            if container_edge.parent_id != room_id:
                continue
            container_node = sg.node_dict.get(container_id)
            if container_node is None or container_node.is_virtual():
                continue
            if container_node.category not in _OPENABLE_CATEGORIES:
                continue
            ai2thor_container_id = epog_to_ai2thor.get(container_id)
            if ai2thor_container_id is None:
                continue
            # Walk to container (EPoG logical walk + physical teleport)
            from pog.planning.action import Action, ActionType as _AT
            robot_id = sg.robot_node_id
            self._proc_env.step(
                Action(((robot_id, container_id), (robot_id, container_id)),
                       action_type=_AT.Walk)
            )
            # Teleport to nearest reachable position to container, facing it
            container_si = container_node.semantic_info or {}
            if isinstance(container_si, dict):
                cpos = container_si.get("position", {})
                cx, cz = float(cpos.get("x", room_x)), float(cpos.get("z", room_z))
            else:
                cx, cz = room_x, room_z
            nearest = nav_map.find_nearest_node(cx, cz)
            # Compute yaw angle to face the container from the nav position
            dx_face = cx - nearest[0]
            dz_face = cz - nearest[1]
            yaw = math.degrees(math.atan2(dx_face, dz_face)) % 360
            cur_pos = controller.last_event.metadata["agent"]["position"]
            tp_event = controller.step(
                "TeleportFull",
                position={"x": nearest[0], "y": agent_y, "z": nearest[1]},
                rotation={"x": 0.0, "y": yaw, "z": 0.0},
                horizon=0.0, standing=True,
            )
            if tp_event.metadata.get("lastActionSuccess", False):
                dx = nearest[0] - cur_pos["x"]
                dz = nearest[1] - cur_pos["z"]
                self.total_distance_traveled += math.sqrt(dx * dx + dz * dz)
            else:
                logger.warning("_walk_to_room: TeleportFull to container %s at %s failed",
                               ai2thor_container_id, nearest)
            # Attempt to open container
            open_event = controller.step("OpenObject", objectId=ai2thor_container_id)
            if not open_event.metadata.get("lastActionSuccess", False):
                err_msg = open_event.metadata.get("errorMessage", "unknown")
                logger.warning("_walk_to_room: OpenObject failed for %s: %s (tp_ok=%s, nearest=%s)",
                               ai2thor_container_id, err_msg,
                               tp_event.metadata.get("lastActionSuccess"), nearest)
                continue
            self._open_containers.add(str(container_id))
            # Scan for newly visible objects after opening (LookDown to see inside)
            _collect_visible(controller.step("LookDown", degrees=45))
            _collect_visible(controller.step("Pass"))
            for _ in range(3):
                controller.step("RotateRight", degrees=90)
                _collect_visible(controller.step("Pass"))
                _collect_visible(controller.step("LookDown", degrees=45))
                controller.step("LookUp", degrees=45)
            controller.step("LookUp", degrees=45)  # restore horizon
            logger.info("_walk_to_room: opened %s(%d), scanning for contents",
                        container_node.category, container_id)
            # Close container after scanning
            close_event = controller.step("CloseObject", objectId=ai2thor_container_id)
            if close_event.metadata.get("lastActionSuccess", False):
                self._open_containers.discard(str(container_id))

        # Re-map after container scans (new objects may now be visible)
        visible_epog_ids = {
            ai2thor_to_epog[aid]
            for aid in visible_ai2thor_ids
            if aid in ai2thor_to_epog
        }

        logger.info(
            "_walk_to_room: room %d — %d positions, %d AI2THOR visible, %d EPoG nodes",
            room_id, n_successful, len(visible_ai2thor_ids), len(visible_epog_ids),
        )

        # Build observation from visible edges only
        state: Dict[str, List] = {}
        new_nodes: Dict[str, Dict] = {}
        for child_id, edge in sg.edge_dict.items():
            if child_id in visible_epog_ids:
                state.setdefault(edge.relation_type, []).append(
                    (str(child_id), str(edge.parent_id))
                )
                # Collect node metadata for KG node auto-creation
                node = sg.node_dict.get(child_id)
                if node is not None and not node.is_virtual():
                    subtype = "room" if node.is_room() else (
                        "receptacle" if node.category in _RECEPTACLE_CATEGORIES else "object"
                    )
                    new_nodes[str(child_id)] = {
                        "category": node.category,
                        "subtype": subtype,
                        "node_type": _node_type(node.category),
                    }

        return Observation(
            success=True,
            state=state,
            metadata={"room": str(room_id), "new_nodes": new_nodes},
        )

    def _sample_scan_positions(
        self, room_x: float, room_z: float
    ) -> List[tuple]:
        """Return up to ``n_scan_positions`` reachable positions spread around
        (room_x, room_z) using farthest-point sampling within ``scan_radius``.

        Farthest-point sampling maximises spatial coverage: each new point is
        chosen as the candidate farthest from all already-selected points.
        The room centre (nearest grid node) is always included first.
        """
        nav_map = self._proc_env.nav_map

        # Candidates: reachable positions within scan_radius of room centre
        candidates = [
            (x, z)
            for x, z in zip(nav_map.reachable_xs, nav_map.reachable_zs)
            if (x - room_x) ** 2 + (z - room_z) ** 2 <= self.scan_radius ** 2
        ]

        if not candidates:
            # Fallback: just the nearest grid node
            return [nav_map.find_nearest_node(room_x, room_z)]

        # Seed with the room-centre nearest node
        seed = nav_map.find_nearest_node(room_x, room_z)
        selected: List[tuple] = [seed]

        remaining = [p for p in candidates if p != seed]
        while len(selected) < self.n_scan_positions and remaining:
            # Pick the candidate that maximises minimum distance to selected set
            best = max(
                remaining,
                key=lambda p: min(
                    (p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2
                    for s in selected
                ),
            )
            selected.append(best)
            remaining.remove(best)

        return selected

    def _build_ai2thor_to_epog_map(self) -> Dict[str, int]:
        """Build a mapping from AI2THOR objectId → EPoG node_id.

        AI2THOR objectIds are stored in each SceneNode's semantic_info['id']
        field (e.g. 'Apple|2|3|4'). This mapping is derived from the current
        state_graph and is valid for the lifetime of this scene.
        """
        sg = self._proc_env.state_graph
        mapping: Dict[str, int] = {}
        for nid, node in sg.node_dict.items():
            if node.is_virtual():
                continue
            si = node.semantic_info
            if not si:
                continue
            # semantic_info['id'] is the AI2THOR objectId string
            ai2thor_id = si.get("id") if isinstance(si, dict) else getattr(si, "get", lambda k: None)("id")
            if ai2thor_id:
                mapping[ai2thor_id] = nid
            # Also try 'assetId' as fallback (some nodes only have this)
            asset_id = si.get("assetId") if isinstance(si, dict) else None
            if asset_id and ai2thor_id is None:
                mapping[asset_id] = nid
        return mapping

    def _execute_goal_str(self, goal_str: str, kg: Any = None) -> "Observation":
        """Parse 'on(child_id,parent_id)' and execute Walk+Pick+Walk+Place."""
        try:
            rel = goal_str.split("(")[0].strip()
            args = goal_str.split("(")[1].rstrip(")").split(",")
            child_id = int(args[0].strip())
            parent_id = int(args[1].strip())
        except (IndexError, ValueError):
            logger.warning("_execute_goal_str: cannot parse '%s'", goal_str)
            return Observation(success=False, state={}, metadata={"error": f"bad goal: {goal_str}"})
        return self._execute_goal_sequence(child_id, parent_id, kg=kg)

    def _execute_pddl_plan(self, plan_actions: List[str], kg: Any = None) -> "Observation":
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
                    obs = self._execute_goal_sequence(child_id, parent_id, kg=kg)
                    last_obs = obs
                    if not obs.success:
                        return obs
                    continue
                except ValueError:
                    pass
            logger.warning("_execute_pddl_plan: cannot parse action '%s', skipping", act_str)
        return last_obs

    def _execute_goal_sequence(self, child_id: int, parent_id: int,
                               kg: Any = None) -> "Observation":
        """Execute Walk→Pick→Walk→Place to achieve on(child_id, parent_id).

        Steps:
        1. Walk robot to child's current receptacle.
        2. Pick child from its current parent.
        3. Walk robot to target parent.
        4. Place child on target parent.
        Returns Observation with success reflecting whether goal was achieved.

        kg: optional KnowledgeGraph. When provided, fails immediately if the
            child's location is not known in the KG (no hidden-state assistance).
        """
        from pog.planning.action import Action, ActionType

        sg = self._proc_env.state_graph

        # Check if child is already in robot's hand (picked up during POMCP inner loop)
        child_in_hand = (
            child_id not in sg.edge_dict
            and (sg.robot_root == child_id or sg.robot.has_node(child_id))
        )

        # KG-awareness check: if KG provided and child location unknown, fail.
        # This prevents D-steps from using hidden simulator state.
        if kg is not None and not child_in_hand:
            child_id_str = str(child_id)
            kg_edges = kg.get_edges(child_id_str)
            if not kg_edges:
                logger.warning(
                    "_execute_goal_sequence: child %d location unknown in KG — D-step fails",
                    child_id,
                )
                return Observation(
                    success=False, state={},
                    metadata={"error": f"child {child_id} location unknown in KG"},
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

    def get_node_category(self, node_id: str) -> Optional[str]:
        """Return the EPoG category string for a node (e.g. 'Apple', 'Plate').

        Used by the agent's LLM room-ranking to pass a meaningful object
        category instead of a numeric node ID.
        """
        if not self._initialized:
            return None
        try:
            node = self._proc_env.state_graph.node_dict.get(int(node_id))
            return node.category if node else None
        except (ValueError, TypeError):
            return None

    def get_current_room_id(self) -> Optional[str]:
        """Return the node id string of the room the robot is currently in."""
        return self._current_room_id

    def get_open_containers(self) -> set:
        """Return the set of node id strings for currently open containers."""
        return set(self._open_containers)

    def get_total_distance(self) -> float:
        """Return cumulative metres navigated since last reset."""
        return self.total_distance_traveled

    def execute_up_plan(self, plan_actions: List[str], kg: Any = None) -> "Observation":
        """Execute a list of UP action strings produced by KGAdaptDomain.

        Format: ``'action_name(arg1, arg2, ...)'`` where args are KG node id
        strings (same ids used in KnowledgeGraph nodes).

        Returns the last observation, or a failure observation on first error.
        """
        last_obs = Observation(success=True, state={})
        for act_str in plan_actions:
            obs = self._execute_up_action(act_str, kg=kg)
            last_obs = obs
            if not obs.success:
                logger.warning("execute_up_plan: action '%s' failed, aborting plan", act_str)
                return obs
        return last_obs

    def _execute_up_action(self, act_str: str, kg: Any = None) -> "Observation":
        """Dispatch one UP action string to the appropriate env primitive."""
        if "(" not in act_str:
            logger.warning("_execute_up_action: cannot parse '%s'", act_str)
            return Observation(success=False, state={})

        name, rest = act_str.split("(", 1)
        name = name.strip()
        args = [a.strip() for a in rest.rstrip(")").split(",")]

        if name == "navigate":
            # navigate(src_room, dst_room)
            dst = args[1]
            try:
                return self._walk_to_room(int(dst))
            except (ValueError, IndexError):
                logger.warning("navigate: bad room id '%s'", dst)
                return Observation(success=False, state={})

        if name == "pickup":
            # pickup(obj, room)
            return self.execute({"action": "PickUp", "object": args[0]}, kg=kg)

        if name in ("put_on", "put_in"):
            # put_on(obj, surface, room) / put_in(obj, container, room)
            obj_str, target_str = args[0], args[1]
            try:
                return self._execute_goal_sequence(int(obj_str), int(target_str), kg=kg)
            except (ValueError, IndexError):
                logger.warning("%s: invalid ids %s", name, args)
                return Observation(success=False, state={})

        if name == "open_container":
            # open_container(container, room)
            return self._open_container(args[0])

        if name == "close_container":
            # close_container(container, room)
            return self._close_container(args[0])

        if name == "take_from_container":
            # take_from_container(obj, container, room)
            # Container must already be open; PickUp handles the rest.
            return self.execute({"action": "PickUp", "object": args[0]}, kg=kg)

        if name == "toggle_on":
            return self._toggle_object(args[0], on=True)

        if name == "toggle_off":
            return self._toggle_object(args[0], on=False)

        if name == "drop":
            # drop is a no-op in EPoG (object stays in robot hand until placed)
            return Observation(success=True, state={})

        logger.warning("_execute_up_action: unknown action '%s'", name)
        return Observation(success=False, state={})

    def _build_epog_to_ai2thor_map(self) -> Dict[int, str]:
        """Reverse of _build_ai2thor_to_epog_map: epog_node_id → ai2thor_objectId."""
        return {v: k for k, v in self._build_ai2thor_to_epog_map().items()}

    def _open_container(self, container_id_str: str) -> "Observation":
        """Open a container (Fridge, Drawer, etc.) via AI2Thor OpenObject."""
        try:
            container_id = int(container_id_str)
        except ValueError:
            logger.warning("_open_container: invalid id '%s'", container_id_str)
            return Observation(success=False, state={})

        epog_to_ai2thor = self._build_epog_to_ai2thor_map()
        ai2thor_id = epog_to_ai2thor.get(container_id)
        if ai2thor_id is None:
            logger.warning("_open_container: no AI2Thor id for node %d", container_id)
            return Observation(success=False, state={})

        from pog.planning.action import Action, ActionType
        sg = self._proc_env.state_graph
        robot_id = sg.robot_node_id
        # Walk to the container first
        self._proc_env.step(
            Action(((robot_id, container_id), (robot_id, container_id)),
                   action_type=ActionType.Walk)
        )
        controller = self._proc_env.controller
        event = controller.step("OpenObject", objectId=ai2thor_id)
        if not event.metadata.get("lastActionSuccess", False):
            logger.warning("_open_container: OpenObject failed for %s", ai2thor_id)
            return Observation(success=False, state={},
                               metadata={"error": f"OpenObject failed for {ai2thor_id}"})

        self._open_containers.add(container_id_str)
        epog_obs = self._proc_env.get_observations()
        return _epog_obs_to_kg_observation(epog_obs)

    def _close_container(self, container_id_str: str) -> "Observation":
        """Close a container via AI2Thor CloseObject."""
        try:
            container_id = int(container_id_str)
        except ValueError:
            logger.warning("_close_container: invalid id '%s'", container_id_str)
            return Observation(success=False, state={})

        epog_to_ai2thor = self._build_epog_to_ai2thor_map()
        ai2thor_id = epog_to_ai2thor.get(container_id)
        if ai2thor_id is None:
            logger.warning("_close_container: no AI2Thor id for node %d", container_id)
            return Observation(success=False, state={})

        controller = self._proc_env.controller
        event = controller.step("CloseObject", objectId=ai2thor_id)
        if event.metadata.get("lastActionSuccess", False):
            self._open_containers.discard(container_id_str)

        epog_obs = self._proc_env.get_observations()
        return _epog_obs_to_kg_observation(epog_obs)

    def _toggle_object(self, obj_id_str: str, on: bool) -> "Observation":
        """Toggle an appliance on or off via AI2Thor."""
        try:
            obj_id = int(obj_id_str)
        except ValueError:
            return Observation(success=False, state={})

        epog_to_ai2thor = self._build_epog_to_ai2thor_map()
        ai2thor_id = epog_to_ai2thor.get(obj_id)
        if ai2thor_id is None:
            return Observation(success=False, state={})

        controller = self._proc_env.controller
        action = "ToggleObjectOn" if on else "ToggleObjectOff"
        controller.step(action, objectId=ai2thor_id)
        epog_obs = self._proc_env.get_observations()
        return _epog_obs_to_kg_observation(epog_obs)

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
