import pytest
from unittest.mock import MagicMock
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.system_validator import SystemValidator


def _make_schema() -> HumanSchema:
    return HumanSchema(
        deterministic_candidates=["on", "in", "open"],
        always_uncertain=["holding", "visible"],
        ontology={}
    )


def test_validator_recalibrate_hard_blocked():
    schema = _make_schema()
    validator = SystemValidator(schema)
    tag = PredicateTag(name="holding", certainty=0.9)
    validator.recalibrate(tag)
    assert tag.label == "U"
    assert tag.certainty == 0.0


def test_validator_recalibrate_with_history():
    schema = _make_schema()
    validator = SystemValidator(schema)
    for _ in range(3):
        validator.record_execution("on", success=True, obs_kl=0.0)
    validator.record_execution("on", success=False, obs_kl=0.5)

    tag = PredicateTag(name="on", certainty=0.9)
    validator.recalibrate(tag, llm_certainty=0.9)
    assert 0.0 <= tag.certainty <= 1.0
    assert tag.source == "system"


def test_validator_success_rate_no_history():
    schema = _make_schema()
    validator = SystemValidator(schema)
    assert validator.get_success_rate("on") == 1.0


def test_validator_success_rate_with_history():
    schema = _make_schema()
    validator = SystemValidator(schema)
    validator.record_execution("on", success=True)
    validator.record_execution("on", success=False)
    assert validator.get_success_rate("on") == pytest.approx(0.5)


def test_validator_validate_tags():
    schema = _make_schema()
    validator = SystemValidator(schema)
    tags = {
        "on": PredicateTag(name="on", certainty=0.9),
        "holding": PredicateTag(name="holding", certainty=0.9),
    }
    result = validator.validate_tags(tags)
    assert result["holding"].label == "U"
    assert result["on"].source == "system"
