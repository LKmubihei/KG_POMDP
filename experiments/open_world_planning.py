"""Open-World Long-Horizon Planning experiment.

Demonstrates LLM-driven task decomposition with ?Category placeholders
that are lazily resolved during room-search execution.

Run:
    PYTHONPATH=src .venv/bin/python experiments/open_world_planning.py
"""
from __future__ import annotations
import json
import logging
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from kg_adapt.agent import KGAdaptAgent
from kg_adapt.kg.graph import KGEdge, KGNode, KnowledgeGraph
from kg_adapt.tagger.human_schema import HumanSchema

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Static decompositions served by the mock LLM
# ---------------------------------------------------------------------------
TASK_DECOMPOSITIONS: Dict[str, List[Dict[str, Any]]] = {
    "prepare breakfast": [
        {
            "relation": "on",
            "child_category": "Apple",
            "parent_category": "Plate",
            "predicate_name": "apple_on_plate",
            "certainty_hint": 0.0,
        },
        {
            "relation": "on",
            "child_category": "Plate",
            "parent_category": "DiningTable",
            "predicate_name": "plate_on_table",
            "certainty_hint": 1.0,
        },
        {
            "relation": "on",
            "child_category": "Fork",
            "parent_category": "DiningTable",
            "predicate_name": "fork_on_table",
            "certainty_hint": 0.0,
        },
    ],
}

# Room-ranking order (Kitchen first for food items)
ROOM_RANKING = ["Kitchen", "DiningRoom", "LivingRoom", "Bedroom"]

# Certainty used for all predicates when annotator is called
ANNOTATION_CERTAINTY = 0.6


# ---------------------------------------------------------------------------
# Mock LLM client (mimics openai.ChatCompletion interface)
# ---------------------------------------------------------------------------
@dataclass
class _MockMessage:
    content: str


@dataclass
class _MockChoice:
    message: _MockMessage


@dataclass
class _MockResponse:
    choices: List[_MockChoice]


class MockLLMClient:
    """Deterministic mock that handles three call types from KGAdaptAgent."""

    def __init__(self) -> None:
        self._completions = _CompletionsProxy(self)

    @property
    def chat(self) -> "_ChatProxy":
        return _ChatProxy(self)

    def _handle(self, messages: List[Dict[str, str]]) -> str:
        content = messages[-1]["content"]

        # 1. Task decomposition call
        if "Decompose into ordered atomic steps" in content:
            for goal, steps in TASK_DECOMPOSITIONS.items():
                if goal in content:
                    return json.dumps(steps)
            return "[]"

        # 2. Room-ranking call
        if "Rank these rooms" in content:
            # Extract available room types from prompt
            try:
                after = content.split("Available rooms:")[1].split("\n")[0].strip()
                available: List[str] = json.loads(after)
            except Exception:
                available = list(ROOM_RANKING)
            ordered = [r for r in ROOM_RANKING if r in available]
            remaining = [r for r in available if r not in ordered]
            return json.dumps(ordered + remaining)

        # 3. Certainty annotation call
        if "Predicates to annotate" in content:
            try:
                after = content.split("Predicates to annotate:")[1].strip()
                predicates: List[str] = json.loads(after)
            except Exception:
                predicates = []
            result = [
                {"predicate": p, "certainty": ANNOTATION_CERTAINTY,
                 "rationale": "mock annotation"}
                for p in predicates
            ]
            return json.dumps(result)

        return "[]"


class _ChatProxy:
    def __init__(self, client: MockLLMClient) -> None:
        self._client = client

    @property
    def completions(self) -> "_CompletionsProxy":
        return _CompletionsProxy(self._client)


class _CompletionsProxy:
    def __init__(self, client: MockLLMClient) -> None:
        self._client = client

    def create(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
    ) -> _MockResponse:
        content = self._client._handle(messages)
        return _MockResponse(choices=[_MockChoice(message=_MockMessage(content=content))])


# ---------------------------------------------------------------------------
# Observation stub
# ---------------------------------------------------------------------------
@dataclass
class MockObs:
    success: bool
    state: Dict[str, Any]


# ---------------------------------------------------------------------------
# Open-world mock environment
#
# When the robot walks to a room the env adds KGNodes+edges so that
# get_nodes_by_category() finds objects after the visit.
# ---------------------------------------------------------------------------
class OpenWorldMockEnv:
    """Mock environment that reveals objects when the robot enters a room."""

    def __init__(self, kg: KnowledgeGraph, scene: Dict[str, Any]) -> None:
        """
        Args:
            kg: Shared KG (modified in-place on room visits).
            scene: Mapping room_id → list of (node_id, category, receptacle_id).
        """
        self._kg = kg
        self._scene = scene  # {room_id: [(obj_id, category, recep_id), ...]}
        self._visited: set = set()

    def execute(self, action: Dict[str, Any]) -> MockObs:
        act = action.get("action", "")

        # Walk to a room → reveal objects in that room
        if act.startswith("WalkToRoom_"):
            room_id = act.split("WalkToRoom_")[1]
            if room_id not in self._visited:
                self._visited.add(room_id)
                self._reveal_room(room_id)
            return MockObs(success=True, state={})

        # AchieveGoal → always succeed for demo purposes
        if act == "AchieveGoal":
            goal = action.get("goal", "")
            logger.info("  AchieveGoal: %s → success", goal)
            return MockObs(success=True, state={})

        # observe / other
        return MockObs(success=True, state={})

    def _reveal_room(self, room_id: str) -> None:
        objects = self._scene.get(room_id, [])
        for obj_id, category, recep_id in objects:
            if not self._kg.get_node(obj_id):
                self._kg.add_node(KGNode(
                    id=obj_id,
                    type="object",
                    attributes={"category": category},
                    certainty=0.9,
                ))
            if recep_id and not self._kg.get_node(recep_id):
                # receptacle already in KG typically, but add if missing
                pass
            if recep_id:
                self._kg.add_edge(KGEdge(
                    src=obj_id,
                    dst=recep_id,
                    relation="on",
                    weight=0.9,
                    source="observed",
                ))
        if objects:
            logger.info("  Revealed %d object(s) in room %s", len(objects), room_id)


# ---------------------------------------------------------------------------
# Experiment helpers
# ---------------------------------------------------------------------------
def _build_base_kg() -> KnowledgeGraph:
    """Build a minimal KG with rooms and one receptacle (Plate/DiningTable known)."""
    kg = KnowledgeGraph()
    rooms = [
        ("room_kitchen", "Kitchen"),
        ("room_dining", "DiningRoom"),
        ("room_living", "LivingRoom"),
    ]
    for rid, rtype in rooms:
        kg.add_node(KGNode(
            id=rid, type="location",
            attributes={"subtype": "room", "room_type": rtype},
            certainty=1.0,
        ))

    # Plate and DiningTable are already known (certainty_hint=1.0 in decomposition)
    kg.add_node(KGNode(
        id="plate_01", type="object",
        attributes={"category": "Plate"},
        certainty=1.0,
    ))
    kg.add_node(KGNode(
        id="table_01", type="object",
        attributes={"category": "DiningTable"},
        certainty=1.0,
    ))
    kg.add_edge(KGEdge(src="plate_01", dst="table_01", relation="on", weight=1.0))
    return kg


def _build_scene() -> Dict[str, Any]:
    """Scene: Apple+Fork are in the Kitchen, discovered on room visit."""
    return {
        "room_kitchen": [
            ("apple_01", "Apple", "plate_01"),
            ("fork_01", "Fork", "table_01"),
        ],
    }


def _run_experiment(run_id: int, kg: KnowledgeGraph) -> Dict[str, Any]:
    scene = _build_scene()
    env = OpenWorldMockEnv(kg, scene)
    schema = HumanSchema(
        deterministic_candidates=["plate_on_table"],
        always_uncertain=[],
    )
    client = MockLLMClient()
    agent = KGAdaptAgent(schema=schema, kg=kg, llm_client=client, llm_model="mock")
    result = agent.decompose_and_run("prepare breakfast", env)
    result["rooms_visited"] = len(env._visited)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("Open-World Planning — two-run comparison")
    print("=" * 60)

    # Run 1: fresh KG (Apple, Fork unknown)
    print("\n[Run 1] Fresh KG — Apple/Fork are ?-placeholders, rooms searched")
    kg1 = _build_base_kg()
    r1 = _run_experiment(1, kg1)
    print(f"  completed={r1['completed']}  outer_steps={r1['outer_steps']}"
          f"  rooms_visited={r1['rooms_visited']}"
          f"  failed={r1['failed_steps']}")

    # Run 2: enriched KG — reuse kg1 which now has Apple+Fork from Run 1
    print("\n[Run 2] Enriched KG — Apple/Fork resolved immediately")
    r2 = _run_experiment(2, kg1)
    print(f"  completed={r2['completed']}  outer_steps={r2['outer_steps']}"
          f"  rooms_visited={r2['rooms_visited']}"
          f"  failed={r2['failed_steps']}")

    print("\nDone.")
    if r1["completed"] and r2["completed"]:
        sys.exit(0)
    else:
        print("WARNING: one or both runs did not complete", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
