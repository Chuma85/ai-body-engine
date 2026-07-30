"""Offline-only shadow comparison foundation."""

from .comparator import ComparisonStatus, MeasurementComparison, compare_measurements
from .evaluator import ShadowComparisonResult, ShadowEvaluator
from .evidence import NormalizedMeasurementEvidence, NormalizedScanEvidence
from .manifest import EvidenceManifestV1, build_evidence_manifest
from .request import BodyEngineRequestV1, build_body_engine_request

__all__ = [
    "ComparisonStatus",
    "MeasurementComparison",
    "NormalizedMeasurementEvidence",
    "NormalizedScanEvidence",
    "ShadowComparisonResult",
    "ShadowEvaluator",
    "EvidenceManifestV1",
    "BodyEngineRequestV1",
    "build_evidence_manifest",
    "build_body_engine_request",
    "compare_measurements",
]
