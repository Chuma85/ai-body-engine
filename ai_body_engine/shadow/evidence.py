from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

from ai_body_engine.contracts.body_engine_result_v1 import (
    DatasetClassification,
    Provenance,
    assert_safe_metadata,
)


EVIDENCE_SCHEMA_VERSION = "normalized-scan-evidence/1.0.0"
SAFE_REFERENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{2,127}")


@dataclass(frozen=True)
class NormalizedMeasurementEvidence:
    sourceKey: str
    value: float | None
    unit: str
    confidence: float | None
    provenance: tuple[Provenance, ...]

    def __post_init__(self) -> None:
        if not self.sourceKey.strip() or not self.unit.strip() or not self.provenance:
            raise ValueError("measurement evidence requires key, unit, and provenance")
        if self.value is not None and not math.isfinite(self.value):
            raise ValueError("measurement evidence value must be finite")
        if self.confidence is not None and (
            not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1
        ):
            raise ValueError("measurement evidence confidence must be between 0 and 1")


@dataclass(frozen=True)
class EvidenceTiming:
    receivedAt: str
    normalizedAt: str
    normalizationDurationMs: int

    def __post_init__(self) -> None:
        if self.normalizationDurationMs < 0:
            raise ValueError("normalization duration cannot be negative")


@dataclass(frozen=True)
class NormalizedScanEvidence:
    schemaVersion: str
    evidenceReference: str
    measurements: tuple[NormalizedMeasurementEvidence, ...]
    provenance: tuple[Provenance, ...]
    timing: EvidenceTiming
    datasetClassification: DatasetClassification
    mannequinMetadata: dict[str, Any] | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.schemaVersion != EVIDENCE_SCHEMA_VERSION:
            raise ValueError(f"unsupported evidence schema: {self.schemaVersion}")
        if not SAFE_REFERENCE.fullmatch(self.evidenceReference):
            raise ValueError("evidenceReference must be an opaque internal reference")
        if not self.provenance:
            raise ValueError("evidence manifest requires provenance")
        assert_safe_metadata(self.to_manifest())

    def to_manifest(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schemaVersion,
            "evidenceReference": self.evidenceReference,
            "datasetClassification": self.datasetClassification.value,
            "measurementCount": len(self.measurements),
            "mannequinMetadata": self.mannequinMetadata,
            "warnings": list(self.warnings),
        }
