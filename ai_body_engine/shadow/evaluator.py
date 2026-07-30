from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any

from ai_body_engine.contracts.body_engine_result_v1 import (
    BodyEngineResultV1,
    DatasetClassification,
    ENGINE_VERSION,
    OperatingMode,
)

from .comparator import (
    ComparisonPolicy,
    ComparisonStatus,
    MeasurementComparison,
    compare_measurements,
)
from .evidence import NormalizedScanEvidence
from .serializer import deterministic_hash


COMPARISON_VERSION = "shadow-comparison/1.0.0"
TAXONOMY_VERSION = "tailormade-canonical-taxonomy/1.0.0"


@dataclass(frozen=True)
class EvidenceManifest:
    schemaVersion: str
    bodyEngineVersion: str
    taxonomyVersion: str
    comparisonVersion: str
    datasetClassification: str
    timestamp: str
    provenance: tuple[dict[str, Any], ...]
    measurementManifest: tuple[dict[str, Any], ...]
    deterministicHash: str


@dataclass(frozen=True)
class ShadowComparisonResult:
    evaluationVersion: str
    evaluationTimestamp: str
    operatingMode: str
    customerImpact: bool
    comparisons: tuple[MeasurementComparison, ...]
    missingMeasurements: tuple[str, ...]
    extraMeasurements: tuple[str, ...]
    mappingWarnings: tuple[str, ...]
    taxonomyWarnings: tuple[str, ...]
    evidenceManifest: EvidenceManifest
    comparisonFingerprint: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["comparisons"] = [item.to_dict() for item in self.comparisons]
        return json.loads(json.dumps(payload))


class ShadowEvaluator:
    """Pure local evaluator. It exposes no transport and has zero customer impact."""

    def __init__(self, policy: ComparisonPolicy = ComparisonPolicy()) -> None:
        self.policy = policy

    def evaluate(
        self,
        evidence: NormalizedScanEvidence,
        engine_result: BodyEngineResultV1,
        evaluation_timestamp: str,
    ) -> ShadowComparisonResult:
        if engine_result.operatingMode is not OperatingMode.OFFLINE_RESEARCH:
            raise ValueError("ABE-2 evaluation is restricted to OFFLINE_RESEARCH")
        if evidence.datasetClassification is not engine_result.datasetClassification:
            raise ValueError(
                "evidence and engine result dataset classifications must match"
            )
        if (
            evidence.datasetClassification
            is not DatasetClassification.SYNTHETIC_RESEARCH
        ):
            raise ValueError(
                "ABE-2 fixtures and evaluation are restricted to SYNTHETIC_RESEARCH"
            )
        comparisons = compare_measurements(
            evidence.measurements, engine_result, self.policy
        )
        missing = tuple(
            sorted(
                {
                    item.canonicalKey
                    for item in comparisons
                    if item.canonicalKey
                    and item.comparisonStatus
                    in {
                        ComparisonStatus.MISSING_ENGINE,
                        ComparisonStatus.MISSING_PROVIDER,
                    }
                }
            )
        )
        extra = tuple(
            sorted(
                item.sourceKey
                for item in comparisons
                if item.comparisonStatus
                in {
                    ComparisonStatus.UNKNOWN,
                    ComparisonStatus.AMBIGUOUS,
                    ComparisonStatus.UNMAPPED,
                }
            )
        )
        mapping_warnings = tuple(
            sorted({warning for item in comparisons for warning in item.warnings})
        )
        taxonomy_warnings = tuple(
            sorted(
                {
                    f"{item.sourceKey}: {item.comparisonStatus.value}"
                    for item in comparisons
                    if item.comparisonStatus
                    in {ComparisonStatus.UNKNOWN, ComparisonStatus.AMBIGUOUS}
                }
            )
        )
        measurement_manifest = tuple(item.to_dict() for item in comparisons)
        provenance = tuple(asdict(item) for item in evidence.provenance)
        hash_input = {
            "schemaVersion": evidence.schemaVersion,
            "bodyEngineVersion": engine_result.engineVersion or ENGINE_VERSION,
            "taxonomyVersion": TAXONOMY_VERSION,
            "comparisonVersion": COMPARISON_VERSION,
            "datasetClassification": evidence.datasetClassification.value,
            "timestamp": evaluation_timestamp,
            "provenance": provenance,
            "measurementManifest": measurement_manifest,
        }
        manifest_hash = deterministic_hash(hash_input)
        manifest = EvidenceManifest(**hash_input, deterministicHash=manifest_hash)
        fingerprint = deterministic_hash(
            {
                "manifestHash": manifest_hash,
                "engineRunId": engine_result.runId,
                "evidenceReference": evidence.evidenceReference,
            }
        )
        return ShadowComparisonResult(
            COMPARISON_VERSION,
            evaluation_timestamp,
            OperatingMode.OFFLINE_RESEARCH.value,
            False,
            comparisons,
            missing,
            extra,
            mapping_warnings,
            taxonomy_warnings,
            manifest,
            fingerprint,
        )
