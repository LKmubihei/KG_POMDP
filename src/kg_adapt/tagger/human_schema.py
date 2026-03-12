from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List
import yaml

__all__ = ["HumanSchema"]


@dataclass
class HumanSchema:
    """Human-defined schema for predicates and constraints."""

    deterministic_candidates: List[str]
    always_uncertain: List[str]
    ontology: Dict[str, Any] = field(default_factory=dict)

    def is_candidate(self, predicate: str) -> bool:
        """Return True if predicate is a deterministic candidate (not hard-blocked)."""
        if predicate in self.always_uncertain:
            return False
        return predicate in self.deterministic_candidates

    @classmethod
    def load(cls, predicates_path: str, constraints_path: str) -> "HumanSchema":
        """Load schema from YAML files."""
        with open(predicates_path) as f:
            pred_data = yaml.safe_load(f) or {}
        with open(constraints_path) as f:
            const_data = yaml.safe_load(f) or {}

        return cls(
            deterministic_candidates=[str(p) for p in pred_data.get("deterministic_candidates", [])],
            always_uncertain=[str(p) for p in const_data.get("always_uncertain", [])],
            ontology=pred_data.get("ontology", {}),
        )
