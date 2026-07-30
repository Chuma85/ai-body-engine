from __future__ import annotations

from dataclasses import dataclass

from ai_body_engine.contracts.body_engine_result_v1 import CANONICAL_MEASUREMENTS

from .comparator import ComparisonPolicy


TOLERANCE_POLICY_VERSION = "offline-evaluation-thresholds/1.0.0"


@dataclass(frozen=True)
class EvaluationTolerance:
    canonicalMeasurementKey: str
    absoluteTolerance: float
    canonicalUnit: str
    percentageTolerance: float | None
    policyVersion: str
    rationale: str


class OfflineEvaluationTolerancePolicy(ComparisonPolicy):
    """Research comparison thresholds; these are not production fit tolerances."""

    def threshold(self, canonical_key: str) -> EvaluationTolerance:
        if canonical_key not in CANONICAL_MEASUREMENTS:
            raise ValueError("unknown measurement has no evaluation tolerance")
        return EvaluationTolerance(
            canonical_key,
            self.tolerance_for(canonical_key),
            CANONICAL_MEASUREMENTS[canonical_key][2],
            None,
            TOLERANCE_POLICY_VERSION,
            "Offline regression comparison threshold; not a production fit tolerance.",
        )
