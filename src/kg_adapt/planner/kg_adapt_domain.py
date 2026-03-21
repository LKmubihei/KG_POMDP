"""KG-ADAPT domain definition for unified_planning.

Design principles
-----------------
1. **Single-parent type hierarchy** (UP constraint: UserType has one father):
     entity_t → room_t | obj_t
   Object roles (pickupable, receptacle, container, togglable) are expressed as
   *static boolean fluents*, not as subtypes.  This avoids the multi-parent
   diamond problem (e.g. Bowl is both pickupable and a receptacle).

2. **No derived predicates** (UP reader / solver compatibility):
   ``holding`` is an explicit fluent toggled by pickup / put / drop action
   effects, instead of being derived from ``∃x. held(x)``.
   ``receptacle_empty`` is similarly managed explicitly.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

import unified_planning as up
from unified_planning.shortcuts import (
    BoolType,
    Fluent,
    InstantaneousAction,
    Not,
    Object,
    Problem,
    UserType,
)

if TYPE_CHECKING:
    from kg_adapt.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

__all__ = ["KGAdaptDomain"]

# ---------------------------------------------------------------------------
# AI2-THOR category sets
# ---------------------------------------------------------------------------

# Categories that can be opened / closed (need open_container action)
_OPENABLE_CATEGORIES: Set[str] = {
    "Refrigerator", "Drawer", "Cabinet", "Microwave", "Safe",
    "Fridge",  # alias sometimes used
}

# Categories that can be toggled (on/off appliances)
_TOGGLABLE_CATEGORIES: Set[str] = {
    "StoveBurner", "Microwave", "CoffeeMachine", "Toaster",
    "Faucet", "LightSwitch",
}


class KGAdaptDomain:
    """Builds a unified_planning Problem from a KnowledgeGraph.

    Usage::

        domain = KGAdaptDomain()
        problem = domain.build_problem(kg, goal_conditions=[
            "on(apple_1, counterTop_3)",
            "inside(fridge_2, butter_1)",
        ])
    """

    # ------------------------------------------------------------------
    # Types
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        # --- root type ---
        self.entity_t = UserType("entity")
        # --- single-parent subtypes ---
        self.room_t = UserType("room", father=self.entity_t)
        self.obj_t  = UserType("obj",  father=self.entity_t)

        # --- static capability fluents (set once at problem init) ---
        self.is_pickupable = Fluent("is_pickupable", BoolType(), o=self.obj_t)
        self.is_receptacle = Fluent("is_receptacle", BoolType(), o=self.obj_t)
        self.is_container  = Fluent("is_container",  BoolType(), o=self.obj_t)
        self.is_togglable  = Fluent("is_togglable",  BoolType(), o=self.obj_t)

        # --- dynamic state fluents ---
        self.robot_in     = Fluent("robot_in",     BoolType(), r=self.room_t)
        self.obj_in_room  = Fluent("obj_in_room",  BoolType(), o=self.obj_t, r=self.room_t)
        # placement relations
        self.f_on     = Fluent("f_on",     BoolType(), surface=self.obj_t, o=self.obj_t)
        self.f_inside = Fluent("f_inside", BoolType(), container=self.obj_t, o=self.obj_t)
        # robot hand
        self.held    = Fluent("held",    BoolType(), o=self.obj_t)
        # Explicit "holding" flag — no derived predicate needed
        self.holding = Fluent("holding", BoolType())
        # container door state
        self.container_open = Fluent("container_open", BoolType(), o=self.obj_t)
        # appliance state
        self.toggled = Fluent("toggled", BoolType(), o=self.obj_t)

        self._actions = self._build_actions()

    # ------------------------------------------------------------------
    # Internal: action definitions
    # ------------------------------------------------------------------

    def _build_actions(self) -> List[InstantaneousAction]:
        actions: List[InstantaneousAction] = []

        # ---- navigate(src_room, dst_room) ----
        navigate = InstantaneousAction("navigate",
                                       src=self.room_t, dst=self.room_t)
        src, dst = navigate.parameter("src"), navigate.parameter("dst")
        navigate.add_precondition(self.robot_in(src))
        navigate.add_effect(self.robot_in(src), False)
        navigate.add_effect(self.robot_in(dst), True)
        actions.append(navigate)

        # ---- pickup(o, r) ----
        pickup = InstantaneousAction("pickup", o=self.obj_t, r=self.room_t)
        o, r = pickup.parameter("o"), pickup.parameter("r")
        pickup.add_precondition(self.is_pickupable(o))
        pickup.add_precondition(Not(self.holding()))
        pickup.add_precondition(self.obj_in_room(o, r))
        pickup.add_precondition(self.robot_in(r))
        pickup.add_effect(self.held(o), True)
        pickup.add_effect(self.holding(), True)          # explicit, no derived
        pickup.add_effect(self.obj_in_room(o, r), False)
        actions.append(pickup)

        # ---- drop(o, r) — unplace without target ----
        drop = InstantaneousAction("drop", o=self.obj_t, r=self.room_t)
        o, r = drop.parameter("o"), drop.parameter("r")
        drop.add_precondition(self.held(o))
        drop.add_effect(self.held(o), False)
        drop.add_effect(self.holding(), False)           # explicit clear
        drop.add_effect(self.obj_in_room(o, r), True)
        actions.append(drop)

        # ---- put_on(o, surface, r) — place on top of a receptacle ----
        put_on = InstantaneousAction("put_on",
                                     o=self.obj_t, surface=self.obj_t, r=self.room_t)
        o = put_on.parameter("o")
        surface = put_on.parameter("surface")
        r = put_on.parameter("r")
        put_on.add_precondition(self.held(o))
        put_on.add_precondition(self.is_receptacle(surface))
        put_on.add_precondition(self.obj_in_room(surface, r))
        put_on.add_precondition(self.robot_in(r))
        put_on.add_effect(self.held(o), False)
        put_on.add_effect(self.holding(), False)
        put_on.add_effect(self.f_on(surface, o), True)
        put_on.add_effect(self.obj_in_room(o, r), True)
        actions.append(put_on)

        # ---- take_from_container(o, container, r) — retrieve from openable container ----
        take_from = InstantaneousAction("take_from_container",
                                        o=self.obj_t, container=self.obj_t, r=self.room_t)
        o = take_from.parameter("o")
        container = take_from.parameter("container")
        r = take_from.parameter("r")
        take_from.add_precondition(self.is_pickupable(o))
        take_from.add_precondition(Not(self.holding()))
        take_from.add_precondition(self.is_container(container))
        take_from.add_precondition(self.container_open(container))
        take_from.add_precondition(self.f_inside(container, o))
        take_from.add_precondition(self.obj_in_room(container, r))
        take_from.add_precondition(self.robot_in(r))
        take_from.add_effect(self.held(o), True)
        take_from.add_effect(self.holding(), True)
        take_from.add_effect(self.f_inside(container, o), False)
        take_from.add_effect(self.obj_in_room(o, r), True)
        actions.append(take_from)

        # ---- put_in(o, container, r) — place inside an openable container ----
        put_in = InstantaneousAction("put_in",
                                     o=self.obj_t, container=self.obj_t, r=self.room_t)
        o = put_in.parameter("o")
        container = put_in.parameter("container")
        r = put_in.parameter("r")
        put_in.add_precondition(self.held(o))
        put_in.add_precondition(self.is_container(container))
        put_in.add_precondition(self.container_open(container))
        put_in.add_precondition(self.obj_in_room(container, r))
        put_in.add_precondition(self.robot_in(r))
        put_in.add_effect(self.held(o), False)
        put_in.add_effect(self.holding(), False)
        put_in.add_effect(self.f_inside(container, o), True)
        put_in.add_effect(self.obj_in_room(o, r), True)
        actions.append(put_in)

        # ---- open_container(c, r) ----
        open_c = InstantaneousAction("open_container",
                                     c=self.obj_t, r=self.room_t)
        c, r = open_c.parameter("c"), open_c.parameter("r")
        open_c.add_precondition(self.is_container(c))
        open_c.add_precondition(Not(self.container_open(c)))
        open_c.add_precondition(self.obj_in_room(c, r))
        open_c.add_precondition(self.robot_in(r))
        open_c.add_effect(self.container_open(c), True)
        actions.append(open_c)

        # ---- close_container(c, r) ----
        close_c = InstantaneousAction("close_container",
                                      c=self.obj_t, r=self.room_t)
        c, r = close_c.parameter("c"), close_c.parameter("r")
        close_c.add_precondition(self.is_container(c))
        close_c.add_precondition(self.container_open(c))
        close_c.add_precondition(self.robot_in(r))
        close_c.add_effect(self.container_open(c), False)
        actions.append(close_c)

        # ---- toggle_on(a, r) ----
        toggle_on = InstantaneousAction("toggle_on",
                                        a=self.obj_t, r=self.room_t)
        a, r = toggle_on.parameter("a"), toggle_on.parameter("r")
        toggle_on.add_precondition(self.is_togglable(a))
        toggle_on.add_precondition(Not(self.toggled(a)))
        toggle_on.add_precondition(self.obj_in_room(a, r))
        toggle_on.add_precondition(self.robot_in(r))
        toggle_on.add_effect(self.toggled(a), True)
        actions.append(toggle_on)

        # ---- toggle_off(a, r) ----
        toggle_off = InstantaneousAction("toggle_off",
                                         a=self.obj_t, r=self.room_t)
        a, r = toggle_off.parameter("a"), toggle_off.parameter("r")
        toggle_off.add_precondition(self.is_togglable(a))
        toggle_off.add_precondition(self.toggled(a))
        toggle_off.add_precondition(self.robot_in(r))
        toggle_off.add_effect(self.toggled(a), False)
        actions.append(toggle_off)

        return actions

    # ------------------------------------------------------------------
    # Public: build a UP Problem from a KnowledgeGraph
    # ------------------------------------------------------------------

    def build_problem(
        self,
        kg: "KnowledgeGraph",
        goal_conditions: List[str],
        current_room_id: Optional[str] = None,
        open_containers: Optional[Set[str]] = None,
    ) -> Problem:
        """Translate *kg* into a UP Problem with goals from *goal_conditions*.

        Parameters
        ----------
        kg:
            Current knowledge graph (nodes = objects/rooms, edges = relations).
        goal_conditions:
            List of strings in the form ``"predicate(arg1, arg2)"`` or
            ``"predicate(arg1)"``.  Supported predicates: ``on``, ``inside``,
            ``held``, ``toggled``, ``container_open``.
        current_room_id:
            Node id of the room the robot is currently in.
        open_containers:
            Set of node ids for containers currently open.  Defaults to empty.
        """
        problem = Problem("kg_adapt")
        open_containers = open_containers or set()

        # ---- register all fluents ----
        all_fluents = [
            self.is_pickupable, self.is_receptacle,
            self.is_container, self.is_togglable,
            self.robot_in, self.obj_in_room,
            self.f_on, self.f_inside,
            self.held, self.holding,
            self.container_open, self.toggled,
        ]
        for f in all_fluents:
            problem.add_fluent(f, default_initial_value=False)

        # ---- register all actions ----
        for act in self._actions:
            problem.add_action(act)

        # ---- create UP objects from KG nodes ----
        room_objs: Dict[str, Object] = {}
        obj_objs: Dict[str, Object] = {}

        for node_id, node in kg._nodes.items():
            clean = _sanitize(node_id)
            if node.type == "location":
                category = node.attributes.get("category", "").lower()
                if category == "room":
                    o = Object(clean, self.room_t)
                    room_objs[node_id] = o
                    problem.add_object(o)
                else:
                    # receptacle / furniture treated as obj_t
                    o = Object(clean, self.obj_t)
                    obj_objs[node_id] = o
                    problem.add_object(o)
            elif node.type == "object":
                o = Object(clean, self.obj_t)
                obj_objs[node_id] = o
                problem.add_object(o)
            # "state" nodes are ignored

        # ---- set static capability flags ----
        for node_id, node in kg._nodes.items():
            if node_id not in obj_objs:
                continue
            up_obj = obj_objs[node_id]
            category = node.attributes.get("category", "")
            subtype  = node.attributes.get("subtype", "")

            if subtype == "object":
                # pickupable by default
                problem.set_initial_value(self.is_pickupable(up_obj), True)
            if subtype == "receptacle" or category in _RECEPTACLE_CATEGORIES_SET:
                problem.set_initial_value(self.is_receptacle(up_obj), True)
            if category in _OPENABLE_CATEGORIES:
                problem.set_initial_value(self.is_container(up_obj), True)
            if category in _TOGGLABLE_CATEGORIES:
                problem.set_initial_value(self.is_togglable(up_obj), True)

        # ---- set dynamic state from KG edges ----
        # Pass 1: collect all objects inside ANY container (open or closed).
        # These are not directly accessible via pickup — they need
        # take_from_container — so we suppress their obj_in_room flag.
        inside_container: Set[str] = set()
        for (src, dst, rel), edge in kg._edges.items():
            if edge.weight >= 0.5 and rel in ("in", "inside") and dst in obj_objs:
                inside_container.add(src)

        # Pass 2: set fluents
        for (src, dst, rel), edge in kg._edges.items():
            if edge.weight < 0.5:
                continue
            src_up = obj_objs.get(src)
            dst_up = obj_objs.get(dst) or room_objs.get(dst)
            if src_up is None or dst_up is None:
                continue

            if rel == "on" and dst in obj_objs:
                problem.set_initial_value(self.f_on(dst_up, src_up), True)
            elif rel in ("in", "inside") and dst in obj_objs:
                problem.set_initial_value(self.f_inside(dst_up, src_up), True)
            elif dst in room_objs and rel in ("in_room", "located_in", "in", "on"):
                # Any relation whose destination is a room → coarse room location.
                # "in"/"on" is used by EPoG for receptacle→room edges.
                if src not in inside_container:
                    problem.set_initial_value(self.obj_in_room(src_up, dst_up), True)

        # ---- robot location ----
        if current_room_id and current_room_id in room_objs:
            problem.set_initial_value(
                self.robot_in(room_objs[current_room_id]), True
            )

        # ---- open containers ----
        for cid in open_containers:
            if cid in obj_objs:
                problem.set_initial_value(
                    self.container_open(obj_objs[cid]), True
                )

        # ---- parse and set goals ----
        all_up_objs = {**room_objs, **obj_objs}
        _set_goals(problem, goal_conditions, all_up_objs, self)

        return problem


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Replicate the set from ai2thor_env for capability detection
_RECEPTACLE_CATEGORIES_SET: Set[str] = {
    "CounterTop", "DiningTable", "Desk", "Sofa", "Faucet",
    "Shelf", "Cabinet", "Drawer", "Refrigerator", "Bathtub",
    "Bed", "Dresser", "SinkBasin", "GarbageCan", "Microwave",
    "StoveBurner", "CoffeeTable", "SideTable", "Ottoman",
    "LaundryHamper", "Safe", "Toilet",
}


def _sanitize(node_id: str) -> str:
    """Convert a node id to a valid UP identifier (no spaces / special chars)."""
    return node_id.replace(" ", "_").replace("-", "_").replace(".", "_")


def _set_goals(
    problem: Problem,
    goal_conditions: List[str],
    all_up_objs: Dict[str, Object],
    domain: "KGAdaptDomain",
) -> None:
    """Parse goal strings and add them to the problem.

    Supported formats (predicate name → UP fluent mapping):
      on(surface_id, obj_id)         → f_on
      inside(container_id, obj_id)   → f_inside
      held(obj_id)                    → held
      container_open(container_id)   → container_open
      toggled(appliance_id)          → toggled
    """
    _pred_map = {
        "on":             (domain.f_on,           2),
        "inside":         (domain.f_inside,        2),
        "held":           (domain.held,            1),
        "container_open": (domain.container_open,  1),
        "toggled":        (domain.toggled,          1),
        "obj_in_room":    (domain.obj_in_room,     2),
    }

    for cond in goal_conditions:
        cond = cond.strip()
        if "(" not in cond:
            logger.warning("_set_goals: cannot parse '%s', skipping", cond)
            continue
        pred_name = cond[:cond.index("(")]
        args_str  = cond[cond.index("(") + 1:cond.rindex(")")]
        arg_ids   = [a.strip() for a in args_str.split(",") if a.strip()]

        if pred_name not in _pred_map:
            logger.warning("_set_goals: unknown predicate '%s', skipping", pred_name)
            continue
        fluent, arity = _pred_map[pred_name]
        if len(arg_ids) != arity:
            logger.warning(
                "_set_goals: '%s' expects %d args, got %d", pred_name, arity, len(arg_ids)
            )
            continue

        up_args = []
        ok = True
        for aid in arg_ids:
            if aid not in all_up_objs:
                logger.warning("_set_goals: object '%s' not in KG, skipping goal", aid)
                ok = False
                break
            up_args.append(all_up_objs[aid])

        if ok:
            problem.add_goal(fluent(*up_args))
