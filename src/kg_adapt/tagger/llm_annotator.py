from __future__ import annotations
import json
import logging
from typing import Any, Dict, List
from kg_adapt.tagger.predicate_tag import PredicateTag

logger = logging.getLogger(__name__)

__all__ = ["LLMAnnotator"]

_PROMPT_TEMPLATE = """You are helping classify predicates for a robot task planner.

Task: {task}
Relevant knowledge graph context: {kg_context}

For each predicate listed below, estimate the probability (0.0 to 1.0) that its value
can be treated as deterministic (fully observable, reliably achieved) in this task context.

Predicates to annotate: {predicates}

Respond ONLY with a JSON array, one object per predicate:
[{{"predicate": "<name>", "certainty": <float 0-1>, "rationale": "<one sentence>"}}]
"""


class LLMAnnotator:
    """Layer 2 certainty annotator using LLM calls."""

    def __init__(self, client: Any, model: str = "gpt-4o") -> None:
        self.client = client
        self.model = model

    def annotate(self, task: str, predicates: List[str],
                 kg_context: Dict[str, Any]) -> Dict[str, PredicateTag]:
        """Return certainty tags for each predicate.

        Falls back to certainty=0.5 (U) for any malformed LLM output.
        """
        prompt = _PROMPT_TEMPLATE.format(
            task=task,
            kg_context=json.dumps(kg_context, default=str),
            predicates=predicates
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            raw = response.choices[0].message.content
            items = json.loads(raw)
            tags: Dict[str, PredicateTag] = {}
            for item in items:
                pred = item["predicate"]
                certainty = float(item["certainty"])
                if not 0.0 <= certainty <= 1.0:
                    raise ValueError(f"out-of-range certainty {certainty}")
                tags[pred] = PredicateTag(
                    name=pred, certainty=certainty, source="llm",
                    evidence={"rationale": item.get("rationale", "")}
                )
            for p in predicates:
                if p not in tags:
                    tags[p] = PredicateTag(name=p, certainty=0.5, source="llm")
            return tags
        except Exception as exc:
            logger.warning("LLM annotation failed (%s), using fallback 0.5", exc)
            return {p: PredicateTag(name=p, certainty=0.5, source="llm")
                    for p in predicates}
