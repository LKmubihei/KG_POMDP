import pytest
from kg_adapt.tagger.human_schema import HumanSchema


def test_human_schema_load(tmp_path):
    pred_file = tmp_path / "predicates.yaml"
    pred_file.write_text('deterministic_candidates:\n  - "on"\n  - "in"\n')
    const_file = tmp_path / "constraints.yaml"
    const_file.write_text("always_uncertain:\n  - holding\n")

    schema = HumanSchema.load(str(pred_file), str(const_file))
    assert "on" in schema.deterministic_candidates
    assert "holding" in schema.always_uncertain


def test_human_schema_is_deterministic_candidate():
    schema = HumanSchema(
        deterministic_candidates=["on", "in"],
        always_uncertain=["holding"],
        ontology={}
    )
    assert schema.is_candidate("on") is True
    assert schema.is_candidate("holding") is False
    assert schema.is_candidate("unknown") is False
