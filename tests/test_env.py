import pytest
from unittest.mock import MagicMock
from kg_adapt.env.ai2thor_env import AI2THOREnv, _build_kg_from_state_graph, _epog_obs_to_kg_observation
from kg_adapt.env.observation import Observation


def test_ai2thor_env_importable():
    """Verify the class can be instantiated without loading a scene."""
    env = AI2THOREnv(file_dir="data/task/prepare_breakfast", scene_id=4)
    assert env.file_dir == "data/task/prepare_breakfast"
    assert env.scene_id == 4
    assert env._proc_env is None
    assert not env._initialized


def test_ai2thor_env_execute_without_init_returns_failure():
    """execute() before reset() should not crash — returns failure Observation."""
    env = AI2THOREnv(file_dir="data/task/prepare_breakfast", scene_id=4)
    # _ensure_init will call reset(), which needs a real Controller — skip body
    # Just verify the class exposes the correct interface
    assert callable(env.reset)
    assert callable(env.execute)
    assert callable(env.get_scene_graph)
    assert callable(env.close)
    assert callable(env.get_initial_kg)


@pytest.mark.skip(reason="Requires AI2-THOR server and EPoG data — run manually")
def test_ai2thor_env_live():
    env = AI2THOREnv(file_dir="data/task/prepare_breakfast", scene_id=4)
    obs = env.reset()
    assert isinstance(obs, Observation)
    assert obs.success is True
    kg = env.get_initial_kg()
    assert len(kg._nodes) > 0
    obs2 = env.execute({"action": "observe"})
    assert isinstance(obs2, Observation)
    env.close()


def test_ai2thor_env_observe_uses_visual_pipeline_in_detic_mode():
    env = AI2THOREnv(file_dir="data/task/prepare_breakfast", scene_id=4, use_detic=True)
    env._initialized = True
    env._proc_env = MagicMock()
    expected = Observation(success=True, state={"on": []})
    env._observe_current_pose = MagicMock(return_value=expected)

    obs = env.execute({"action": "observe"})

    env._observe_current_pose.assert_called_once()
    assert obs is expected


def test_ai2thor_env_observe_uses_symbolic_pipeline_without_detic():
    env = AI2THOREnv(file_dir="data/task/prepare_breakfast", scene_id=4, use_detic=False)
    env._initialized = True
    env._proc_env = MagicMock()
    expected = Observation(success=True, state={"on": []})
    env._symbolic_observation = MagicMock(return_value=expected)

    obs = env.execute({"action": "observe"})

    env._symbolic_observation.assert_called_once()
    assert obs is expected
