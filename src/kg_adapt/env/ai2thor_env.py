from __future__ import annotations
from typing import Any, Dict, Optional
from kg_adapt.env.observation import Observation

__all__ = ["AI2THOREnv"]


class AI2THOREnv:
    """AI2-THOR environment wrapper.

    Full implementation integrates with EPoG's env wrapper.
    Currently provides a stub for offline testing.
    """

    def __init__(self, scene: str = "FloorPlan1", **kwargs: Any) -> None:
        self.scene = scene
        self.controller: Optional[Any] = None  # ai2thor.controller.Controller
        self._initialized = False

    def reset(self) -> Observation:
        """Reset environment and return initial observation."""
        return Observation(success=True, state={})

    def execute(self, action: Dict[str, Any]) -> Observation:
        """Execute action and return observation."""
        return Observation(success=True, state={})

    def get_scene_graph(self) -> Dict[str, Any]:
        """Extract scene graph from current state."""
        return {}

    def close(self) -> None:
        """Clean up resources."""
        if self.controller is not None:
            self.controller.stop()  # type: ignore[union-attr]
