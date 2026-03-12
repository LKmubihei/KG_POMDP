import math
import pytest
from unittest.mock import MagicMock
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.tagger.llm_annotator import LLMAnnotator


def test_predicate_tag_defaults_to_uncertain():
    tag = PredicateTag(name="on", certainty=0.5)
    assert tag.label == "U"


def test_predicate_tag_deterministic_above_threshold():
    tag = PredicateTag(name="on", certainty=0.9)
    assert tag.label == "D"


def test_predicate_tag_threshold_configurable():
    tag = PredicateTag(name="on", certainty=0.75, theta=0.7)
    assert tag.label == "D"
    tag2 = PredicateTag(name="on", certainty=0.75, theta=0.8)
    assert tag2.label == "U"


def test_predicate_tag_update_weighted_formula():
    tag = PredicateTag(name="on", certainty=0.5)
    tag.update(alpha=0.3, beta=0.5, gamma=0.2,
               certainty_llm=1.0, success_rate=1.0, obs_kl=0.0)
    assert tag.certainty == pytest.approx(1.0)
    assert tag.source == "system"


def test_predicate_tag_update_clips_to_range():
    tag = PredicateTag(name="on", certainty=0.5)
    tag.update(alpha=0.3, beta=0.5, gamma=0.2,
               certainty_llm=0.0, success_rate=0.0, obs_kl=100.0)
    assert 0.0 <= tag.certainty <= 1.0


def test_llm_annotator_returns_tags():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(
            content='[{"predicate": "on", "certainty": 0.85, "rationale": "test"}]'
        ))]
    )
    annotator = LLMAnnotator(client=mock_client, model="gpt-4o")
    tags = annotator.annotate(task="make_tea", predicates=["on"], kg_context={})
    assert "on" in tags
    assert isinstance(tags["on"], PredicateTag)
    assert tags["on"].certainty == pytest.approx(0.85)


def test_llm_annotator_fallback_on_malformed():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="not valid json"))]
    )
    annotator = LLMAnnotator(client=mock_client, model="gpt-4o")
    tags = annotator.annotate(task="make_tea", predicates=["on"], kg_context={})
    assert tags["on"].certainty == pytest.approx(0.5)
