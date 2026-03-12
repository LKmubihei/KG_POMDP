import pytest
from kg_adapt.env.ai2thor_env import AI2THOREnv
from kg_adapt.env.observation import Observation


def test_ai2thor_env_importable():
    """Verify the class can be imported and instantiated without AI2-THOR running."""
    env = AI2THOREnv(scene="FloorPlan1")
    assert env.scene == "FloorPlan1"
    assert env.controller is None


def test_ai2thor_env_stub_execute():
    """Stub execute returns a valid Observation."""
    env = AI2THOREnv(scene="FloorPlan1")
    obs = env.execute({"action": "MoveAhead"})
    assert isinstance(obs, Observation)


@pytest.mark.skip(reason="Requires AI2-THOR server - run manually")
def test_ai2thor_env_live():
    env = AI2THOREnv(scene="FloorPlan1")
    env.reset()
    obs = env.execute({"action": "MoveAhead"})
    assert obs.success is not None
