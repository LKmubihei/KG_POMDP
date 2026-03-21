from __future__ import annotations
import logging
import math
from typing import Any, Dict, List, Optional
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.tagger.human_schema import HumanSchema

logger = logging.getLogger(__name__)

__all__ = ["SystemValidator"]


class SystemValidator:
    """Layer 3: System validation and dynamic relabeling.

    Uses execution history to recalibrate certainty scores and trigger
    D→U or U→D relabeling.

    In production, recalibration is driven by:
      - success_rate: empirical per-predicate execution success rate (primary signal)
      - obs_kl: observation KL divergence (available when caller provides it;
                defaults to 0.0 if not supplied — effectively disabled)

    The combined certainty formula is:
      certainty = alpha * llm_certainty + beta * success_rate + gamma * (1 - obs_kl_norm)

    Note: obs_kl is not automatically computed from observations in the current
    implementation. Callers must supply it explicitly via record_execution().
    The primary recalibration signal in production is success_rate (beta=0.5).
    """

    def __init__(
        self,
        schema: HumanSchema,
        alpha: float = 0.3,
        beta: float = 0.5,
        gamma: float = 0.2,
        theta: float = 0.8,
    ) -> None:
        self.schema = schema
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.theta = theta
        # Execution history: predicate -> list of (success: bool)
        self._history: Dict[str, List[bool]] = {}
        # Observation KL history: predicate -> list of kl_divergence floats
        self._kl_history: Dict[str, List[float]] = {}

    def record_execution(self, predicate: str, success: bool,
                          obs_kl: float = 0.0) -> None:
        """Record one execution outcome for a predicate."""
        if predicate not in self._history:
            self._history[predicate] = []
            self._kl_history[predicate] = []
        self._history[predicate].append(success)
        self._kl_history[predicate].append(obs_kl)

    def get_success_rate(self, predicate: str) -> float:
        """Return empirical success rate for predicate. Returns 1.0 if no history."""
        history = self._history.get(predicate, [])
        if not history:
            return 1.0
        return sum(history) / len(history)

    def get_mean_kl(self, predicate: str) -> float:
        """Return mean KL divergence for predicate. Returns 0.0 if no history."""
        kl_hist = self._kl_history.get(predicate, [])
        if not kl_hist:
            return 0.0
        return sum(kl_hist) / len(kl_hist)

    def recalibrate(self, tag: PredicateTag,
                     llm_certainty: Optional[float] = None,
                     staleness: float = 1.0,
                     grounded_key: Optional[str] = None) -> PredicateTag:
        """Recalibrate a PredicateTag using execution history and staleness.

        Args:
            tag: The PredicateTag to recalibrate (mutated in place)
            llm_certainty: LLM-provided certainty override. If None, uses tag.certainty.
            staleness: Temporal staleness factor in [0,1] from KG.staleness().
                       1.0 = fresh (no decay), 0.0 = completely stale.
            grounded_key: Grounded step key (e.g. "on(68,54)") for per-step history lookup.
                          If provided, takes priority over tag.name for history lookup.
                          This ensures grounded-step history is actually consumed, not
                          pooled by predicate type.

        Returns:
            The updated tag (same object, mutated).
        """
        # Hard constraint: always_uncertain predicates stay U
        if not self.schema.is_candidate(tag.name):
            tag.certainty = 0.0
            tag.source = "system"
            logger.debug("Hard-blocked %s → U (always_uncertain)", tag.name)
            return tag

        certainty_llm = llm_certainty if llm_certainty is not None else tag.certainty
        # Use grounded_key for history lookup if provided, else fall back to predicate name
        history_key = grounded_key if grounded_key is not None else tag.name
        success_rate = self.get_success_rate(history_key)
        obs_kl = self.get_mean_kl(history_key)

        tag.update(
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            certainty_llm=certainty_llm,
            success_rate=success_rate,
            obs_kl=obs_kl,
            staleness=staleness,
        )

        old_label = "D" if certainty_llm >= self.theta else "U"
        new_label = tag.label
        if old_label != new_label:
            logger.info("Relabeled %s: %s → %s (certainty=%.3f)",
                        tag.name, old_label, new_label, tag.certainty)

        return tag

    def validate_tags(self, tags: Dict[str, PredicateTag]) -> Dict[str, PredicateTag]:
        """Validate and recalibrate a full set of predicate tags."""
        for name, tag in tags.items():
            self.recalibrate(tag)
        return tags
