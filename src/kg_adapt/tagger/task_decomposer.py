from __future__ import annotations
import json
import logging
from dataclasses import dataclass, field
from typing import Any, List

logger = logging.getLogger(__name__)

__all__ = ["DecomposedStep", "LLMTaskDecomposer"]

_PROMPT_TEMPLATE = (
    "A robot must achieve: '{goal}'.\n"
    "Available KG categories: {kg_categories}.\n"
    "Decompose into ordered atomic steps. Respond ONLY with a JSON array:\n"
    '[{{"relation": "on", "child_category": "Apple", '
    '"parent_category": "Plate", "predicate_name": "apple_on_plate", '
    '"certainty_hint": 0.0}}, ...]'
)


@dataclass
class DecomposedStep:
    """One semantic step produced by the LLM task decomposer."""

    relation: str           # "on", "in", "near"
    child_category: str     # e.g. "Apple"
    parent_category: str    # e.g. "Plate"
    predicate_name: str     # e.g. "apple_on_plate"
    certainty_hint: float = 0.0  # 0.0–1.0 (hint for grounding; refined by annotator)

    def __post_init__(self) -> None:
        if not 0.0 <= self.certainty_hint <= 1.0:
            raise ValueError(
                f"certainty_hint must be in [0,1], got {self.certainty_hint}"
            )


class LLMTaskDecomposer:
    """Decompose a natural-language goal into semantic DecomposedSteps via LLM.

    Follows the same client/model pattern as LLMAnnotator.
    Falls back to an empty list on any parse or API error.
    """

    def __init__(self, client: Any, model: str = "gpt-5") -> None:
        self.client = client
        self.model = model

    def decompose(
        self, goal: str, kg_categories: List[str]
    ) -> List[DecomposedStep]:
        """Call LLM to decompose *goal* into an ordered list of DecomposedSteps.

        Args:
            goal: Natural-language task description, e.g. "prepare breakfast".
            kg_categories: Category strings currently present in the KG.

        Returns:
            Ordered list of DecomposedStep; empty on failure.
        """
        prompt = _PROMPT_TEMPLATE.format(
            goal=goal,
            kg_categories=kg_categories,
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            raw = resp.choices[0].message.content.strip()
            return self._parse_response(raw)
        except Exception as exc:
            logger.warning("LLMTaskDecomposer.decompose failed (%s), returning []", exc)
            return []

    def _parse_response(self, raw: str) -> List[DecomposedStep]:
        """Parse LLM JSON output into DecomposedStep list.

        Returns [] on any error so callers never crash.
        """
        try:
            items = json.loads(raw)
            steps: List[DecomposedStep] = []
            for item in items:
                steps.append(
                    DecomposedStep(
                        relation=str(item["relation"]),
                        child_category=str(item["child_category"]),
                        parent_category=str(item["parent_category"]),
                        predicate_name=str(item["predicate_name"]),
                        certainty_hint=float(item.get("certainty_hint", 0.0)),
                    )
                )
            return steps
        except Exception as exc:
            logger.warning("_parse_response failed (%s), returning []", exc)
            return []
