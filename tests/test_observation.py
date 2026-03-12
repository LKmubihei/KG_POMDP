from kg_adapt.env.observation import Observation


def test_observation_creation():
    obs = Observation(success=True, state={"on": [("cup_01", "table_01")]})
    assert obs.success is True
    assert obs.metadata == {}


def test_observation_failed():
    obs = Observation(success=False, state={})
    assert obs.success is False
