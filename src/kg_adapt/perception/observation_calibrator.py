from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

__all__ = ["CalibratedObservation", "ObservationCalibrator"]


@dataclass
class CalibratedObservation:
    """Discrete observation token derived from raw detector confidence."""

    obs_token: str
    raw_confidence: float
    found: bool
    matched_state: str | None = None


class ObservationCalibrator:
    """Map raw model confidence into a compact discrete observation space."""

    _PRESENT_BIN_WEIGHTS: Dict[str, Dict[str, float]] = {
        "inspect_anchor": {
            "very_low": 0.12,
            "low": 0.22,
            "medium": 0.31,
            "high": 0.35,
        },
        "open_container": {
            "very_low": 0.08,
            "low": 0.17,
            "medium": 0.30,
            "high": 0.45,
        },
    }
    _FALSE_POSITIVE_RATE: Dict[str, float] = {
        "inspect_anchor": 0.03,
        "open_container": 0.02,
    }
    _ABSENT_BIN_WEIGHTS: Dict[str, float] = {
        "very_low": 0.70,
        "low": 0.22,
        "medium": 0.07,
        "high": 0.01,
    }

    def __init__(
        self,
        low_threshold: float = 0.2,
        medium_threshold: float = 0.5,
        high_threshold: float = 0.8,
    ) -> None:
        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold

    def bin_confidence(self, score: float) -> str:
        score = max(0.0, min(1.0, score))
        if score <= 0.0:
            return "none"
        if score < self.low_threshold:
            return "very_low"
        if score < self.medium_threshold:
            return "low"
        if score < self.high_threshold:
            return "medium"
        return "high"

    def calibrate_target_scan(
        self,
        object_id: str,
        matched_state_id: str,
        observation: Any,
    ) -> CalibratedObservation:
        """Convert one target-search observation into a discrete confidence token."""
        raw_confidence = 0.0
        found = False
        for instances in observation.state.values():
            for instance in instances:
                if len(instance) >= 2 and str(instance[0]) == object_id:
                    found = True
                    break
            if found:
                break

        if found:
            raw_confidence = float(
                getattr(observation, "metadata", {}).get("detection_scores", {}).get(object_id, 1.0)
            )

        return CalibratedObservation(
            obs_token=self.bin_confidence(raw_confidence),
            raw_confidence=raw_confidence,
            found=found,
            matched_state=matched_state_id if found else None,
        )

    def observation_distribution(
        self,
        *,
        target_present: bool,
        action_type: str,
        detectability: float,
    ) -> Dict[str, float]:
        """Return a calibrated discrete observation likelihood distribution.

        The distribution is action-type dependent and supports small false-positive
        mass when the target is absent, which is more realistic than treating all
        wrong-state observations as deterministic ``none``.
        """
        detectability = max(0.0, min(1.0, detectability))
        if target_present:
            weights = self._PRESENT_BIN_WEIGHTS.get(
                action_type, self._PRESENT_BIN_WEIGHTS["inspect_anchor"]
            )
            dist = {"none": max(0.0, 1.0 - detectability)}
            for bucket, bucket_weight in weights.items():
                dist[bucket] = detectability * bucket_weight
            return self._normalise(dist)

        fp_rate = self._FALSE_POSITIVE_RATE.get(action_type, self._FALSE_POSITIVE_RATE["inspect_anchor"])
        fp_rate *= max(0.25, min(1.0, detectability + 0.2))
        dist = {"none": max(0.0, 1.0 - fp_rate)}
        for bucket, bucket_weight in self._ABSENT_BIN_WEIGHTS.items():
            dist[bucket] = fp_rate * bucket_weight
        return self._normalise(dist)

    def _normalise(self, dist: Dict[str, float]) -> Dict[str, float]:
        total = sum(max(0.0, value) for value in dist.values())
        if total <= 0.0:
            return {"none": 1.0}
        return {key: max(0.0, value) / total for key, value in dist.items()}
