"""Offline-only shadow comparison foundation."""

from .comparator import ComparisonStatus, MeasurementComparison, compare_measurements
from .evaluator import ShadowComparisonResult, ShadowEvaluator
from .evidence import NormalizedMeasurementEvidence, NormalizedScanEvidence

__all__ = [
    "ComparisonStatus",
    "MeasurementComparison",
    "NormalizedMeasurementEvidence",
    "NormalizedScanEvidence",
    "ShadowComparisonResult",
    "ShadowEvaluator",
    "compare_measurements",
]
