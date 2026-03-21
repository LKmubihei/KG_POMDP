from __future__ import annotations
import json
import logging
from typing import Any, Dict, List
from kg_adapt.tagger.predicate_tag import PredicateTag

logger = logging.getLogger(__name__)

__all__ = ["LLMAnnotator"]

_SYSTEM_MSG = (
    "You are an expert robot task planner assistant. "
    "Your job is to classify spatial predicates as deterministic (D) or uncertain (U) "
    "for a given household task.\n\n"
    "Deterministic (certainty ≥ 0.7): the predicate's truth value is reliably known "
    "before execution — e.g. the object's location is fixed, the action always succeeds, "
    "or the robot can directly observe the state.\n"
    "Uncertain (certainty < 0.5): the predicate depends on hidden state, stochastic "
    "outcomes, or objects whose location must be searched for.\n\n"
    "Respond ONLY with a valid JSON array — no explanation, no markdown."
)

_PROMPT_TEMPLATE = """Task the robot must complete: "{task}"

Knowledge graph context (known object locations and relations):
{kg_context}

Predicates to classify:
{predicates}

For each predicate, output one JSON object with:
  "predicate": the predicate name
  "certainty": float 0.0–1.0 (≥0.7 = deterministic, <0.5 = uncertain)
  "rationale": one sentence explaining your reasoning

Example output format:
[
  {{"predicate": "on", "certainty": 0.9, "rationale": "Object location is known in KG and placement is reliable."}},
  {{"predicate": "in", "certainty": 0.2, "rationale": "Container contents are hidden and must be searched."}}
]

Now classify the predicates listed above:"""


class LLMAnnotator:
    """Layer 2 certainty annotator using LLM calls."""

    def __init__(self, client: Any, model: str = "gpt-5") -> None:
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
            predicates=json.dumps(predicates),
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_MSG},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            raw = response.choices[0].message.content
            # Strip <think>...</think> CoT blocks
            import re as _re
            raw = _re.sub(r"<think>.*?</think>", "", raw, flags=_re.DOTALL).strip()
            m = _re.search(r"\[.*\]", raw, _re.DOTALL)
            raw = m.group(0) if m else raw
            items = json.loads(raw)
            # Empty list = LLM explicitly declined to annotate (e.g. mock LLM).
            # Return empty dict so annotate_task() does not override existing labels.
            if not items:
                return {}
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
