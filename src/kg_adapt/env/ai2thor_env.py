from __future__ import annotations

import logging
import math
from types import SimpleNamespace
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
_CONTAINER_FALLBACK_CONFIDENCE = 0.35
_SCAN_POSITION_EPS = 0.15
_SCAN_VIEW_PROFILES = {
    "surface_large": {
        "radius": 0.8,
        "radius_max": 1.45,
        "view_angles": [0, 90, 180, 270],
        "yaw_offsets": [-18, 0, 18],
        "horizons": [20.0, 42.0, 62.0, 78.0],
    },
    "surface_soft": {
        "radius": 1.2,
        "radius_max": 2.0,
        "view_angles": [0, 90, 180, 270],
        "yaw_offsets": [-15, 0, 15],
        "horizons": [15.0, 35.0, 55.0, 70.0],
    },
    "surface_vertical": {
        "radius": 1.0,
        "radius_max": 1.8,
        "view_angles": [0, 120, 240],
        "yaw_offsets": [-20, 0, 20],
        "horizons": [-10.0, 10.0, 30.0, 50.0],
    },
    "surface_basin": {
        "radius": 0.85,
        "radius_max": 1.5,
        "view_angles": [0, 120, 240],
        "yaw_offsets": [-15, 0, 15],
        "horizons": [20.0, 40.0, 60.0, 75.0],
    },
    "surface_small": {
        "radius": 0.95,
        "radius_max": 1.5,
        "view_angles": [0, 120, 240],
        "yaw_offsets": [-15, 0, 15],
        "horizons": [10.0, 30.0, 50.0],
    },
    "container_open": {
        "radius": 0.8,
        "radius_max": 1.4,
        "view_angles": [0, 120, 240],
        "yaw_offsets": [-15, 0, 15],
        "horizons": [10.0, 35.0, 55.0, 72.0],
    },
    "container_large_open": {
        "radius": 0.8,
        "radius_max": 1.35,
        "view_angles": [0, 120, 240],
        "yaw_offsets": [-12, 0, 12],
        "horizons": [12.0, 30.0, 50.0, 70.0],
    },
}
_LARGE_SURFACE_CATEGORIES = {
    "CounterTop", "DiningTable",
}
_SOFT_SURFACE_CATEGORIES = {
    "Bed", "DogBed", "Sofa", "Ottoman",
}
_VERTICAL_SURFACE_CATEGORIES = {
    "Shelf", "Box",
}
_BASIN_SURFACE_CATEGORIES = {
    "Sink", "SinkBasin", "Bathtub", "Toilet", "GarbageCan",
}


def _install_controller_step_budget(
    controller: Any,
    max_controller_steps: Optional[int],
    counter_ref: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Wrap ``controller.step`` with a shared budget counter."""
    if counter_ref is None:
        counter_ref = {"count": 0}
    orig_step = controller.step

    def _budgeted_step(*args, **kwargs):
        if (
            max_controller_steps is not None
            and counter_ref["count"] >= max_controller_steps
        ):
            raise RuntimeError("budget_exhausted")
        counter_ref["count"] += 1
        return orig_step(*args, **kwargs)

    controller.step = _budgeted_step
    return counter_ref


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
                 scan_radius: float = 4.0,
                 use_detic: bool = False,
                 detic_score_thresh: float = 0.2,
                 max_controller_steps: Optional[int] = None) -> None:
        self.file_dir = file_dir
        self.scene_id = scene_id
        self._proc_env: Optional[Any] = None
        self._initialized = False
        self.n_rooms_visited: int = 0
        self._current_room_id: Optional[str] = None
        self._open_containers: set = set()
        self.total_distance_traveled: float = 0.0  # cumulative metres navigated
        self.max_controller_steps = max_controller_steps
        self._controller_step_counter: Dict[str, int] = {"count": 0}
        # Multi-position scan parameters
        self.n_scan_positions = n_scan_positions   # positions per room visit
        self.scan_radius = scan_radius             # max distance from room center (m)
        # Detic visual detection (replaces oracle obj['visible'])
        self._use_detic = use_detic
        self._detic: Optional[Any] = None
        if use_detic:
            from kg_adapt.perception.detic_detector import DeticDetector
            self._detic = DeticDetector(score_thresh=detic_score_thresh)

    def _collect_visible_from_event(
        self,
        event: Any,
        visible_ai2thor_ids: set,
        detection_scores: Dict[str, float],
    ) -> None:
        """Collect visible object ids from one AI2-THOR event."""
        if event is None:
            return
        metadata = getattr(event, "metadata", {}) or {}
        if not metadata.get("lastActionSuccess", True):
            return
        if self._use_detic and self._detic is not None:
            import cv2 as _cv2

            frame = getattr(event, "frame", None)
            if frame is None:
                return
            bgr = _cv2.cvtColor(frame, _cv2.COLOR_RGB2BGR)
            if bgr.shape[0] < 400:
                bgr = _cv2.resize(bgr, (600, 600), interpolation=_cv2.INTER_LINEAR)
            detected_cats = self._detic.detect_all(bgr)
            # Second pass: crop lower 55% of frame (surface area) and upscale.
            # Small objects on tables are typically in the lower portion of the
            # image; upscaling that crop improves recall (TaPA-style surface scan).
            h, w = bgr.shape[:2]
            crop_y = int(h * 0.45)
            surface_crop = bgr[crop_y:, :]
            scale = max(1.0, 600.0 / float(min(surface_crop.shape[:2])))
            surface_up = _cv2.resize(
                surface_crop,
                (int(round(w * scale)), int(round((h - crop_y) * scale))),
                interpolation=_cv2.INTER_LINEAR,
            )
            surface_cats = self._detic.detect_all(surface_up)
            for cat, score in surface_cats.items():
                if score > detected_cats.get(cat, 0.0):
                    detected_cats[cat] = score
            for obj in metadata.get("objects", []):
                cat = obj.get("objectType", "")
                if cat in detected_cats:
                    aid = obj["objectId"]
                    score = float(detected_cats[cat])
                    visible_ai2thor_ids.add(aid)
                    if aid not in detection_scores or score > detection_scores[aid]:
                        detection_scores[aid] = score
        else:
            visible_ai2thor_ids.update(
                obj["objectId"]
                for obj in metadata.get("objects", [])
                if obj.get("visible")
            )

    def _failed_event(self, error: str = "") -> Any:
        return SimpleNamespace(
            metadata={
                "lastActionSuccess": False,
                "errorMessage": error,
                "objects": [],
            },
            frame=None,
        )

    def _build_visual_observation(
        self,
        room_id: Optional[int],
        visible_ai2thor_ids: set,
        detection_scores: Dict[str, float],
        augment_with_epog_visibility: bool = True,
    ) -> Observation:
        """Build a KG observation from the currently visible AI2-THOR object ids."""
        sg = self._proc_env.state_graph
        ai2thor_to_epog = self._build_ai2thor_to_epog_map()
        visible_epog_ids = {
            ai2thor_to_epog[aid]
            for aid in visible_ai2thor_ids
            if aid in ai2thor_to_epog
        }

        if augment_with_epog_visibility:
            try:
                epog_obs = self._proc_env.get_observations()
                for nid in epog_obs.node_visible:
                    node = sg.node_dict.get(nid)
                    if node is not None and not node.is_virtual():
                        visible_epog_ids.add(nid)
            except Exception as exc:
                logger.debug("_build_visual_observation: EPoG get_observations failed: %s", exc)

        state: Dict[str, List] = {}
        new_nodes: Dict[str, Dict] = {}
        for child_id, edge in sg.edge_dict.items():
            if child_id not in visible_epog_ids:
                continue
            state.setdefault(edge.relation_type, []).append((str(child_id), str(edge.parent_id)))
            node = sg.node_dict.get(child_id)
            if node is None or node.is_virtual():
                continue
            subtype = "room" if node.is_room() else (
                "receptacle" if node.category in _RECEPTACLE_CATEGORIES else "object"
            )
            new_nodes[str(child_id)] = {
                "category": node.category,
                "subtype": subtype,
                "node_type": _node_type(node.category),
            }

        epog_detection_scores: Dict[str, float] = {
            str(ai2thor_to_epog[aid]): score
            for aid, score in detection_scores.items()
            if aid in ai2thor_to_epog
        }

        return Observation(
            success=True,
            state=state,
            metadata={
                "room": str(room_id) if room_id is not None else self._current_room_id,
                "new_nodes": new_nodes,
                "detection_scores": epog_detection_scores,
            },
        )

    def _current_room_id_as_int(self) -> Optional[int]:
        if self._current_room_id is None:
            return None
        try:
            return int(self._current_room_id)
        except ValueError:
            return None

    def _anchor_scan_profile(self, category: str, *, opened_container: bool = False) -> Dict[str, Any]:
        if opened_container and category in {"Refrigerator", "Fridge"}:
            return dict(_SCAN_VIEW_PROFILES["container_large_open"])
        if opened_container or category in _OPENABLE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["container_open"])
        if category in _LARGE_SURFACE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["surface_large"])
        if category in _SOFT_SURFACE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["surface_soft"])
        if category in _VERTICAL_SURFACE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["surface_vertical"])
        if category in _BASIN_SURFACE_CATEGORIES:
            return dict(_SCAN_VIEW_PROFILES["surface_basin"])
        return dict(_SCAN_VIEW_PROFILES["surface_small"])

    def _target_xz(self, node_id: int) -> Optional[tuple[float, float]]:
        sg = self._proc_env.state_graph
        node = sg.node_dict.get(node_id)
        if node is None:
            return None
        si = node.semantic_info or {}
        pos = si.get("position", {}) if isinstance(si, dict) else {}
        if not pos:
            return None
        return float(pos.get("x", 0.0)), float(pos.get("z", 0.0))

    def _reachable_points_near_target(
        self,
        *,
        target_x: float,
        target_z: float,
        radius_max: float,
    ) -> List[tuple[float, float]]:
        nav_map = self._proc_env.nav_map
        candidates = []
        max_r2 = radius_max * radius_max
        for x, z in zip(nav_map.reachable_xs, nav_map.reachable_zs):
            dx = x - target_x
            dz = z - target_z
            if dx * dx + dz * dz <= max_r2:
                candidates.append((float(x), float(z)))
        return candidates

    def _select_anchor_viewpoints(
        self,
        *,
        target_x: float,
        target_z: float,
        profile: Dict[str, Any],
    ) -> List[tuple[float, float]]:
        nav_map = self._proc_env.nav_map
        candidates = self._reachable_points_near_target(
            target_x=target_x,
            target_z=target_z,
            radius_max=float(profile["radius_max"]),
        )
        if not candidates:
            nearest = nav_map.find_nearest_node(target_x, target_z)
            return [(float(nearest[0]), float(nearest[1]))]

        desired_radius = float(profile["radius"])
        selected: List[tuple[float, float]] = []
        for angle_deg in profile["view_angles"]:
            theta = math.radians(float(angle_deg))
            desired = (
                target_x + desired_radius * math.sin(theta),
                target_z + desired_radius * math.cos(theta),
            )
            ranked = sorted(
                candidates,
                key=lambda p: (
                    (p[0] - desired[0]) ** 2 + (p[1] - desired[1]) ** 2,
                    (p[0] - target_x) ** 2 + (p[1] - target_z) ** 2,
                ),
            )
            for cand in ranked:
                if all(
                    math.dist(cand, prev) > _SCAN_POSITION_EPS
                    for prev in selected
                ):
                    selected.append(cand)
                    break

        if not selected:
            nearest = nav_map.find_nearest_node(target_x, target_z)
            selected = [(float(nearest[0]), float(nearest[1]))]
        return selected

    def _yaw_towards(
        self,
        *,
        source_x: float,
        source_z: float,
        target_x: float,
        target_z: float,
    ) -> float:
        return math.degrees(math.atan2(target_x - source_x, target_z - source_z)) % 360

    def _teleport_full(
        self,
        *,
        nav_x: float,
        nav_z: float,
        yaw: float,
        horizon: float,
    ) -> Any:
        controller = self._proc_env.controller
        nav_map = self._proc_env.nav_map
        prev_pos = controller.last_event.metadata["agent"]["position"]
        try:
            event = controller.step(
                "TeleportFull",
                position={"x": nav_x, "y": prev_pos["y"], "z": nav_z},
                rotation={"x": 0.0, "y": yaw, "z": 0.0},
                horizon=horizon,
                standing=True,
            )
        except Exception as exc:
            logger.warning(
                "_teleport_full: TeleportFull failed at (%.2f, %.2f), yaw=%.1f, horizon=%.1f: %s",
                nav_x, nav_z, yaw, horizon, exc,
            )
            return self._failed_event(str(exc))
        if event.metadata.get("lastActionSuccess", False):
            dx = nav_x - prev_pos["x"]
            dz = nav_z - prev_pos["z"]
            if abs(dx) > 1e-6 or abs(dz) > 1e-6:
                try:
                    self.total_distance_traveled += nav_map.distance(
                        (prev_pos["x"], prev_pos["z"]), (nav_x, nav_z)
                    )
                except Exception:
                    self.total_distance_traveled += math.sqrt(dx * dx + dz * dz)
        return event

    def _collect_local_anchor_scan(
        self,
        *,
        target_x: float,
        target_z: float,
        profile: Dict[str, Any],
        visible_ai2thor_ids: set,
        detection_scores: Dict[str, float],
    ) -> None:
        viewpoints = self._select_anchor_viewpoints(
            target_x=target_x,
            target_z=target_z,
            profile=profile,
        )
        for nav_x, nav_z in viewpoints:
            base_yaw = self._yaw_towards(
                source_x=nav_x,
                source_z=nav_z,
                target_x=target_x,
                target_z=target_z,
            )
            for yaw_offset in profile["yaw_offsets"]:
                yaw = (base_yaw + float(yaw_offset)) % 360
                for horizon in profile["horizons"]:
                    event = self._teleport_full(
                        nav_x=nav_x,
                        nav_z=nav_z,
                        yaw=yaw,
                        horizon=float(horizon),
                    )
                    if event.metadata.get("lastActionSuccess", False):
                        self._collect_visible_from_event(
                            event, visible_ai2thor_ids, detection_scores
                        )

    def _node_yaw_degrees(self, node_id: int) -> float:
        sg = self._proc_env.state_graph
        node = sg.node_dict.get(node_id)
        if node is None:
            return 0.0
        rotation = (node.semantic_info or {}).get("rotation", {})
        if isinstance(rotation, dict):
            return float(rotation.get("y", 0.0))
        return 0.0

    def _rotate_local_offset(self, dx: float, dz: float, yaw_deg: float) -> tuple[float, float]:
        theta = math.radians(yaw_deg)
        world_dx = dx * math.cos(theta) + dz * math.sin(theta)
        world_dz = -dx * math.sin(theta) + dz * math.cos(theta)
        return world_dx, world_dz

    def _anchor_scan_targets(
        self,
        *,
        node_id: int,
        category: str,
        opened_container: bool = False,
    ) -> List[tuple[float, float]]:
        target_xz = self._target_xz(node_id)
        if target_xz is None:
            return []
        center_x, center_z = target_xz

        sg = self._proc_env.state_graph
        node = sg.node_dict.get(node_id)
        shape = getattr(node, "shape", None)
        size = getattr(shape, "size", None)
        if size is None or len(size) < 3:
            return [(center_x, center_z)]

        size_x = float(size[0])
        size_z = float(size[2])
        yaw_deg = self._node_yaw_degrees(node_id)

        local_offsets: List[tuple[float, float]] = [(0.0, 0.0)]
        if opened_container and category in {"Refrigerator", "Fridge"}:
            x_off = min(0.24 * size_x, 0.26)
            z_off = min(0.16 * size_z, 0.16)
            local_offsets.extend([
                (-x_off, z_off),
                (x_off, z_off),
            ])
        elif category in _LARGE_SURFACE_CATEGORIES:
            axis_dx = min(0.22 * size_x, 0.38)
            axis_dz = min(0.22 * size_z, 0.28)
            local_offsets.extend([
                (-axis_dx, 0.0),
                (axis_dx, 0.0),
                (0.0, -axis_dz),
                (0.0, axis_dz),
            ])

        targets: List[tuple[float, float]] = []
        for local_dx, local_dz in local_offsets:
            world_dx, world_dz = self._rotate_local_offset(local_dx, local_dz, yaw_deg)
            point = (center_x + world_dx, center_z + world_dz)
            if all(math.dist(point, prev) > _SCAN_POSITION_EPS for prev in targets):
                targets.append(point)
        return targets


    def _symbolic_observation(self) -> Observation:
        """Return the current symbolic simulator observation.

        This path is only valid in oracle mode. Detic mode must use one of the
        visual scan helpers instead so category visibility is decided by Detic.
        """
        epog_obs = self._proc_env.get_observations()
        return _epog_obs_to_kg_observation(epog_obs)

    def _observe_current_pose(self) -> Observation:
        """Run a local visual scan from the current pose.

        In Detic mode this is the canonical post-action observation path: the
        returned categories are gated by Detic, not by simulator visibility.
        """
        controller = self._proc_env.controller
        visible_ai2thor_ids: set = set()
        detection_scores: Dict[str, float] = {}

        self._collect_visible_from_event(
            controller.step("Pass"), visible_ai2thor_ids, detection_scores
        )
        self._collect_visible_from_event(
            controller.step("LookUp", degrees=20), visible_ai2thor_ids, detection_scores
        )
        self._collect_visible_from_event(
            controller.step("LookDown", degrees=40), visible_ai2thor_ids, detection_scores
        )
        controller.step("LookUp", degrees=20)
        for _ in range(3):
            controller.step("RotateRight", degrees=90)
            self._collect_visible_from_event(
                controller.step("Pass"), visible_ai2thor_ids, detection_scores
            )

        return self._build_visual_observation(
            room_id=self._current_room_id_as_int(),
            visible_ai2thor_ids=visible_ai2thor_ids,
            detection_scores=detection_scores,
            augment_with_epog_visibility=not self._use_detic,
        )

    def _post_action_observation(self) -> Observation:
        """Return the observation after a manipulation or goal action."""
        if self._use_detic:
            return self._observe_current_pose()
        return self._symbolic_observation()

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
        initial_obs = self._post_action_observation()
        self._controller_step_counter = {"count": 0}
        # Switch Detic to scene-specific vocabulary — covers only categories
        # present in this scene, eliminating false positives from unrelated classes.
        if self._use_detic and self._detic is not None:
            scene_cats = list({
                node.category
                for node in sg.node_dict.values()
                if getattr(node, "category", None) and not node.is_room()
            })
            self._detic.set_vocabulary(scene_cats)
        _install_controller_step_budget(
            self._proc_env.controller,
            self.max_controller_steps,
            self._controller_step_counter,
        )
        return initial_obs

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

    def get_partial_kg(self, known_fraction: float = 0.5,
                       seed: int = 0) -> KnowledgeGraph:
        """Return a partial KG where known_fraction of task objects have known locations.

        This produces a realistic Level-2 partial KG: the robot has prior
        knowledge about some objects (e.g. from a previous task or a map),
        but not all. This enables D/U mixed routing in the task graph.

        Parameters
        ----------
        known_fraction : float
            Fraction of task objects whose locations are included (0.0–1.0).
            Default 0.5 → half known (D-routed), half unknown (U-routed).
        seed : int
            Random seed for reproducibility.
        """
        import random as _random
        self._ensure_init()
        sg = self._proc_env.state_graph
        base_ids = set(sg.get_base_nodes_id())

        # All non-base (task) object node IDs
        all_ids = set(sg.node_dict.keys())
        task_ids = [nid for nid in all_ids if nid not in base_ids
                    and not sg.node_dict[nid].is_room()
                    and not sg.node_dict[nid].is_virtual()]

        rng = _random.Random(seed)
        n_known = max(1, int(len(task_ids) * known_fraction))
        known_task_ids = set(rng.sample(task_ids, min(n_known, len(task_ids))))

        include_ids = base_ids | known_task_ids
        return _build_kg_from_state_graph(sg, include_ids=include_ids)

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
            return self._post_action_observation()

        obj_id_str = action.get("object")
        if obj_id_str is None:
            logger.warning("execute: action '%s' missing 'object' key", action_name)
            return Observation(success=False, state={})

        if action_name == "OpenObject":
            return self._open_container(obj_id_str)

        if action_name == "CloseObject":
            return self._close_container(obj_id_str)

        if action_name == "InspectObject":
            return self._inspect_object(obj_id_str)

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
        return self._post_action_observation()

    def _walk_to_room(self, room_id: int) -> "Observation":
        """Walk robot to room_id and perform a 360° camera scan for visibility.

        Two-phase approach:
        1. Logical walk: EPoG scene-graph update (robot_node_id → room)
        2. Physical teleport: move the AI2THOR agent to the nearest reachable
           grid position to the room center, then execute a 360° rotation scan.

        In oracle mode only simulator-visible objects enter the KG. In Detic
        mode category visibility is gated by Detic detections.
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
        scan_positions = self._sample_scan_positions(room_x, room_z, room_id=room_id)

        # --- Phase 3: multi-position 360° camera scan ---
        ai2thor_to_epog = self._build_ai2thor_to_epog_map()
        visible_ai2thor_ids: set = set()
        agent_y = controller.last_event.metadata["agent"]["position"]["y"]

        # detection_scores: ai2thor_id → max Detic confidence (Detic mode only)
        detection_scores: Dict[str, float] = {}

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
            # Accumulate A* path distance (consistent with EPoG nav_map metric)
            try:
                self.total_distance_traveled += nav_map.distance(
                    (prev_pos["x"], prev_pos["z"]), (nav_x, nav_z)
                )
            except Exception:
                dx = nav_x - prev_pos["x"]
                dz = nav_z - prev_pos["z"]
                self.total_distance_traveled += math.sqrt(dx * dx + dz * dz)
            prev_pos = {"x": nav_x, "z": nav_z}
            n_successful += 1
            for _ in range(4):
                self._collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)
                self._collect_visible_from_event(controller.step("LookUp", degrees=30), visible_ai2thor_ids, detection_scores)
                self._collect_visible_from_event(controller.step("LookDown", degrees=60), visible_ai2thor_ids, detection_scores)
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

        # In Detic mode we avoid symbolic visibility augmentation so the
        # observation is driven purely by visual detections.
        if not self._use_detic:
            try:
                epog_obs = self._proc_env.get_observations()
                for nid in epog_obs.node_visible:
                    node = sg.node_dict.get(nid)
                    if node is not None and not node.is_virtual():
                        visible_epog_ids.add(nid)
            except Exception as _e:
                logger.debug("_walk_to_room: EPoG get_observations failed: %s", _e)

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
            # Re-read agent_y after room scan (LookUp/LookDown may have changed it)
            cur_agent_y = controller.last_event.metadata["agent"]["position"]["y"]
            cur_pos = controller.last_event.metadata["agent"]["position"]
            tp_event = controller.step(
                "TeleportFull",
                position={"x": nearest[0], "y": cur_agent_y, "z": nearest[1]},
                rotation={"x": 0.0, "y": yaw, "z": 0.0},
                horizon=0.0, standing=True,
            )
            if not tp_event.metadata.get("lastActionSuccess", False):
                # Fallback: try candidate positions within 0.5m of container
                fallback_candidates = [
                    (x, z) for x, z in zip(nav_map.reachable_xs, nav_map.reachable_zs)
                    if (x - cx) ** 2 + (z - cz) ** 2 <= 0.5 ** 2
                ]
                for fb_x, fb_z in fallback_candidates:
                    fb_yaw = math.degrees(math.atan2(cx - fb_x, cz - fb_z)) % 360
                    tp_event = controller.step(
                        "TeleportFull",
                        position={"x": fb_x, "y": cur_agent_y, "z": fb_z},
                        rotation={"x": 0.0, "y": fb_yaw, "z": 0.0},
                        horizon=0.0, standing=True,
                    )
                    if tp_event.metadata.get("lastActionSuccess", False):
                        nearest = (fb_x, fb_z)
                        break
                else:
                    logger.warning("_walk_to_room: TeleportFull to container %s at %s failed",
                                   ai2thor_container_id, nearest)
            if tp_event.metadata.get("lastActionSuccess", False):
                try:
                    self.total_distance_traveled += nav_map.distance(
                        (cur_pos["x"], cur_pos["z"]), (nearest[0], nearest[1])
                    )
                except Exception:
                    dx = nearest[0] - cur_pos["x"]
                    dz = nearest[1] - cur_pos["z"]
                    self.total_distance_traveled += math.sqrt(dx * dx + dz * dz)
            # Attempt to open container (forceAction bypasses strict visibility check
            # while still requiring the agent to be physically near the container)
            open_event = controller.step("OpenObject", objectId=ai2thor_container_id,
                                         forceAction=True)
            if not open_event.metadata.get("lastActionSuccess", False):
                err_msg = open_event.metadata.get("errorMessage", "unknown")
                logger.warning("_walk_to_room: OpenObject failed for %s: %s (tp_ok=%s, nearest=%s)",
                               ai2thor_container_id, err_msg,
                               tp_event.metadata.get("lastActionSuccess"), nearest)
                continue
            self._open_containers.add(str(container_id))
            # Scan for newly visible objects after opening (LookDown to see inside)
            self._collect_visible_from_event(controller.step("LookDown", degrees=45), visible_ai2thor_ids, detection_scores)
            self._collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)
            for _ in range(3):
                controller.step("RotateRight", degrees=90)
                self._collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)
                self._collect_visible_from_event(controller.step("LookDown", degrees=45), visible_ai2thor_ids, detection_scores)
                controller.step("LookUp", degrees=45)
            controller.step("LookUp", degrees=45)  # restore horizon
            # Only oracle mode is allowed to use symbolic container-content
            # visibility fallback. Detic mode must rely on visual evidence.
            if not self._use_detic:
                for obj in controller.last_event.metadata["objects"]:
                    receptacles = obj.get("parentReceptacles") or []
                    if ai2thor_container_id in receptacles:
                        visible_ai2thor_ids.add(obj["objectId"])
                        if obj["objectId"] not in detection_scores:
                            detection_scores[obj["objectId"]] = _CONTAINER_FALLBACK_CONFIDENCE
            logger.info("_walk_to_room: opened %s(%d), scanning for contents",
                        container_node.category, container_id)
            # Close container after scanning
            close_event = controller.step("CloseObject", objectId=ai2thor_container_id,
                                          forceAction=True)
            if close_event.metadata.get("lastActionSuccess", False):
                self._open_containers.discard(str(container_id))

        logger.info(
            "_walk_to_room: room %d — %d positions, %d AI2THOR visible, %d EPoG nodes",
            room_id, n_successful, len(visible_ai2thor_ids),
            len({
                ai2thor_to_epog[aid]
                for aid in visible_ai2thor_ids
                if aid in ai2thor_to_epog
            }),
        )
        return self._build_visual_observation(
            room_id=room_id,
            visible_ai2thor_ids=visible_ai2thor_ids,
            detection_scores=detection_scores,
            augment_with_epog_visibility=not self._use_detic,
        )

    def _sample_scan_positions(
        self, room_x: float, room_z: float, room_id: Optional[int] = None
    ) -> List[tuple]:
        """Return up to ``n_scan_positions`` reachable positions covering the room.

        Uses farthest-point sampling over ALL reachable positions within the
        room's bounding box (derived from receptacle positions), rather than a
        fixed radius from the room centre. This ensures full room coverage
        including corners and edges far from the centre.

        Falls back to scan_radius if room bounding box cannot be determined.
        """
        nav_map = self._proc_env.nav_map

        # Determine room bounding box from receptacle positions
        candidates = None
        if room_id is not None:
            sg = self._proc_env.state_graph
            xs, zs = [room_x], [room_z]
            for child_id, edge in sg.edge_dict.items():
                if edge.parent_id != room_id:
                    continue
                node = sg.node_dict.get(child_id)
                if node is None or node.is_virtual():
                    continue
                si = node.semantic_info or {}
                pos = si.get("position", {}) if isinstance(si, dict) else {}
                if pos:
                    xs.append(float(pos.get("x", room_x)))
                    zs.append(float(pos.get("z", room_z)))
            if len(xs) > 1:
                # Expand bounding box by 1m margin
                margin = 1.0
                x_min, x_max = min(xs) - margin, max(xs) + margin
                z_min, z_max = min(zs) - margin, max(zs) + margin
                candidates = [
                    (x, z)
                    for x, z in zip(nav_map.reachable_xs, nav_map.reachable_zs)
                    if x_min <= x <= x_max and z_min <= z <= z_max
                ]

        # Fallback: use scan_radius from room centre
        if not candidates:
            candidates = [
                (x, z)
                for x, z in zip(nav_map.reachable_xs, nav_map.reachable_zs)
                if (x - room_x) ** 2 + (z - room_z) ** 2 <= self.scan_radius ** 2
            ]

        if not candidates:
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
            return self._post_action_observation()

        if parent_id not in sg.node_dict:
            logger.warning("_execute_goal_sequence: parent %d not in node_dict", parent_id)
            return Observation(success=False, state={},
                               metadata={"error": f"parent {parent_id} not in graph"})

        if not child_in_hand:
            # KG-guided navigation: walk to the location predicted by KG (highest-confidence edge),
            # not the simulator's ground truth. If KG location is wrong, Pick will fail,
            # returning False and triggering D→U downgrade in the agent.
            robot_id = sg.robot_node_id
            if kg is not None:
                best_edge = None
                if hasattr(kg, "best_location"):
                    best_edge, _ = kg.best_location(str(child_id))
                if best_edge is None:
                    kg_edges = kg.get_edges(str(child_id))
                    if kg_edges:
                        best_edge = max(kg_edges, key=lambda e: e.weight)
                if best_edge is not None:
                    kg_parent_id = int(best_edge.dst)
                    # Walk to KG-predicted location
                    self._proc_env.step(
                        Action(((robot_id, kg_parent_id), (robot_id, kg_parent_id)), action_type=ActionType.Walk)
                    )
                    # Try to pick from KG-predicted location
                    _, is_skip = self._proc_env.step(
                        Action(((kg_parent_id, child_id), None), action_type=ActionType.Pick)
                    )
                    if is_skip:
                        logger.warning(
                            "_execute_goal_sequence: Pick(%d) from KG-predicted parent %d failed — "
                            "KG location stale, D-step fails to trigger D→U downgrade",
                            child_id, kg_parent_id,
                        )
                        return Observation(success=False, state={},
                                           metadata={"error": f"Pick({child_id}) from KG parent {kg_parent_id} failed"})
                else:
                    # No KG edges — should have been caught by KG-awareness check above
                    return Observation(success=False, state={},
                                       metadata={"error": f"child {child_id} has no KG edges"})
            else:
                # No KG provided — fall back to simulator ground truth (Oracle mode)
                current_parent = sg.edge_dict[child_id].parent_id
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
        obs = self._post_action_observation()
        obs.success = achieved
        logger.info(
            "_execute_goal_sequence: on(%d,%d) %s",
            child_id, parent_id, "achieved" if achieved else "FAILED",
        )
        if achieved:
            write_through = self._manipulation_write_through_locations(child_id, parent_id)
            if write_through:
                obs.metadata = dict(obs.metadata or {})
                obs.metadata["write_through_locations"] = write_through
        return obs

    def _manipulation_write_through_locations(
        self,
        child_id: int,
        parent_id: int,
    ) -> List[Dict[str, Any]]:
        """Return authoritative KG write-through entries after a successful goal.

        We always commit the manipulated child's final parent. If the target
        parent is itself a movable object (for example a Plate acting as a
        temporary support), we also commit that parent's own support location so
        it can be reused immediately by the next task step.
        """
        sg = self._proc_env.state_graph
        entries: List[Dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()

        def _append_location(obj_id: int) -> None:
            if obj_id not in sg.edge_dict:
                return
            edge = sg.edge_dict[obj_id]
            key = (str(obj_id), str(edge.parent_id), str(edge.relation_type))
            if key in seen:
                return
            seen.add(key)
            entries.append(
                {
                    "src": str(obj_id),
                    "dst": str(edge.parent_id),
                    "relation": str(edge.relation_type),
                    "confidence": 1.0,
                }
            )

        _append_location(child_id)

        parent_node = sg.node_dict.get(parent_id)
        if (
            parent_node is not None
            and not parent_node.is_virtual()
            and not parent_node.is_room()
            and parent_node.category not in _RECEPTACLE_CATEGORIES
        ):
            _append_location(parent_id)

        return entries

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

    def get_nav_distance(self, node_id: str) -> Optional[float]:
        """Return A* navigation distance (metres) from current agent position
        to the nearest reachable position adjacent to node_id.

        Used by _search_receptacles_for_object to rank receptacles by proximity.
        Returns None if distance cannot be computed (node unknown, no nav_map).
        """
        if not self._initialized:
            return None
        try:
            nid = int(node_id)
        except (ValueError, TypeError):
            return None
        sg = self._proc_env.state_graph
        node = sg.node_dict.get(nid)
        if node is None:
            return None
        si = node.semantic_info or {}
        pos = si.get("position", {}) if isinstance(si, dict) else {}
        if not pos:
            return None
        goal_x, goal_z = float(pos.get("x", 0.0)), float(pos.get("z", 0.0))
        agent_pos = self._proc_env.controller.last_event.metadata["agent"]["position"]
        try:
            return self._proc_env.nav_map.distance(
                (agent_pos["x"], agent_pos["z"]), (goal_x, goal_z)
            )
        except Exception:
            dx = goal_x - agent_pos["x"]
            dz = goal_z - agent_pos["z"]
            import math as _math
            return _math.sqrt(dx * dx + dz * dz)

    def get_current_room_id(self) -> Optional[str]:
        """Return the node id string of the room the robot is currently in."""
        return self._current_room_id

    def get_open_containers(self) -> set:
        """Return the set of node id strings for currently open containers."""
        return set(self._open_containers)

    def get_total_distance(self) -> float:
        """Return cumulative metres navigated since last reset."""
        return self.total_distance_traveled

    def get_controller_steps(self) -> int:
        """Return controller.step calls used since the task run started."""
        return self._controller_step_counter.get("count", 0)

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
        """Open a container and return a visually grounded observation."""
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
        container_node = sg.node_dict.get(container_id)
        # Walk to the container first
        self._proc_env.step(
            Action(((robot_id, container_id), (robot_id, container_id)),
                   action_type=ActionType.Walk)
        )
        controller = self._proc_env.controller
        target_xz = self._target_xz(container_id)
        profile = self._anchor_scan_profile(
            container_node.category if container_node is not None else "container",
            opened_container=True,
        )

        open_success = False
        if target_xz is None:
            event = controller.step("OpenObject", objectId=ai2thor_id, forceAction=True)
            open_success = bool(event.metadata.get("lastActionSuccess", False))
        else:
            target_x, target_z = target_xz
            viewpoints = self._select_anchor_viewpoints(
                target_x=target_x,
                target_z=target_z,
                profile=profile,
            )
            for nav_x, nav_z in viewpoints:
                base_yaw = self._yaw_towards(
                    source_x=nav_x,
                    source_z=nav_z,
                    target_x=target_x,
                    target_z=target_z,
                )
                attempted = False
                for yaw_offset in profile["yaw_offsets"]:
                    attempted = True
                    tp_event = self._teleport_full(
                        nav_x=nav_x,
                        nav_z=nav_z,
                        yaw=(base_yaw + float(yaw_offset)) % 360,
                        horizon=0.0,
                    )
                    if not tp_event.metadata.get("lastActionSuccess", False):
                        continue
                    open_event = controller.step("OpenObject", objectId=ai2thor_id, forceAction=True)
                    if open_event.metadata.get("lastActionSuccess", False):
                        open_success = True
                        break
                if open_success:
                    break
                if attempted:
                    logger.debug(
                        "_open_container: open retry failed from viewpoint (%.2f, %.2f) for %s",
                        nav_x, nav_z, ai2thor_id,
                    )

        if not open_success:
            logger.warning("_open_container: OpenObject failed for %s", ai2thor_id)
            return Observation(
                success=False,
                state={},
                metadata={"error": f"OpenObject failed for {ai2thor_id}"},
            )

        self._open_containers.add(container_id_str)
        visible_ai2thor_ids: set = set()
        detection_scores: Dict[str, float] = {}
        if target_xz is not None:
            for target_x, target_z in self._anchor_scan_targets(
                node_id=container_id,
                category=container_node.category if container_node is not None else "container",
                opened_container=True,
            ):
                self._collect_local_anchor_scan(
                    target_x=target_x,
                    target_z=target_z,
                    profile=profile,
                    visible_ai2thor_ids=visible_ai2thor_ids,
                    detection_scores=detection_scores,
                )
        else:
            self._collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)

        if not self._use_detic:
            for obj in controller.last_event.metadata["objects"]:
                receptacles = obj.get("parentReceptacles") or []
                if ai2thor_id in receptacles:
                    visible_ai2thor_ids.add(obj["objectId"])
                    if obj["objectId"] not in detection_scores:
                        detection_scores[obj["objectId"]] = _CONTAINER_FALLBACK_CONFIDENCE

        room_id = None
        try:
            room_id = int(self._current_room_id) if self._current_room_id is not None else None
        except ValueError:
            room_id = None
        return self._build_visual_observation(
            room_id=room_id,
            visible_ai2thor_ids=visible_ai2thor_ids,
            detection_scores=detection_scores,
            augment_with_epog_visibility=not self._use_detic,
        )

    def _inspect_object(self, object_id_str: str) -> "Observation":
        """Move near an object/receptacle and return a local visual scan observation."""
        try:
            object_id = int(object_id_str)
        except ValueError:
            logger.warning("_inspect_object: invalid id '%s'", object_id_str)
            return Observation(success=False, state={})

        sg = self._proc_env.state_graph
        if object_id not in sg.node_dict:
            logger.warning("_inspect_object: node %d not in scene graph", object_id)
            return Observation(success=False, state={})

        from pog.planning.action import Action, ActionType

        robot_id = sg.robot_node_id
        self._proc_env.step(
            Action(((robot_id, object_id), (robot_id, object_id)), action_type=ActionType.Walk)
        )
        controller = self._proc_env.controller
        visible_ai2thor_ids: set = set()
        detection_scores: Dict[str, float] = {}
        target_xz = self._target_xz(object_id)
        node = sg.node_dict.get(object_id)
        profile = self._anchor_scan_profile(node.category if node is not None else "anchor")
        if target_xz is not None:
            for target_x, target_z in self._anchor_scan_targets(
                node_id=object_id,
                category=node.category if node is not None else "anchor",
                opened_container=False,
            ):
                self._collect_local_anchor_scan(
                    target_x=target_x,
                    target_z=target_z,
                    profile=profile,
                    visible_ai2thor_ids=visible_ai2thor_ids,
                    detection_scores=detection_scores,
                )
        else:
            self._collect_visible_from_event(controller.step("Pass"), visible_ai2thor_ids, detection_scores)

        room_id = None
        try:
            room_id = int(self._current_room_id) if self._current_room_id is not None else None
        except ValueError:
            room_id = None
        return self._build_visual_observation(
            room_id=room_id,
            visible_ai2thor_ids=visible_ai2thor_ids,
            detection_scores=detection_scores,
            augment_with_epog_visibility=not self._use_detic,
        )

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
        return self._post_action_observation()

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
        return self._post_action_observation()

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
