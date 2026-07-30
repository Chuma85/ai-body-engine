from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
import json
import re
from typing import Any

from ai_body_engine.contracts.body_engine_result_v1 import (
    CONTRACT_VERSION,
    ENGINE_VERSION,
    CANONICAL_MEASUREMENTS,
    DatasetClassification,
    OperatingMode,
    Provenance,
    assert_safe_metadata,
    normalize_value,
    resolve_measurement_key,
)

from .evidence import NormalizedScanEvidence
from .evaluator import COMPARISON_VERSION, TAXONOMY_VERSION
from .serializer import deterministic_hash


MANIFEST_SCHEMA_VERSION = "evidence-manifest/1.0.0"
NORMALIZATION_VERSION = "normalized-scan-evidence/1.0.0"
MEASUREMENT_SCHEMA_VERSION = "canonical-measurement/1.0.0"
ADAPTER_CONTRACT_VERSION = "offline-shadow-adapter/1.0.0"
REQUEST_SCHEMA_VERSION = "body-engine-request/1.0.0"


class PrivacyClassification(str, Enum):
    SYNTHETIC_NO_PERSONAL_DATA = "SYNTHETIC_NO_PERSONAL_DATA"


class ConsentClassification(str, Enum):
    NOT_REQUIRED_SYNTHETIC = "NOT_REQUIRED_SYNTHETIC"


@dataclass(frozen=True)
class EvidenceManifestV1:
    manifestId: str
    manifestSchemaVersion: str
    createdAt: str
    operatingMode: str
    datasetClassification: str
    privacyClassification: str
    consentClassification: str
    sourceType: str
    sourceEvidenceFingerprint: str
    normalizedMeasurementFingerprint: str
    normalizationVersion: str
    measurementSchemaVersion: str
    taxonomyVersion: str
    adapterContractVersion: str
    bodyEngineRequestSchemaVersion: str
    bodyEngineResultSchemaVersion: str
    shadowComparisonVersion: str
    engineVersion: str
    providerIdentity: str | None
    providerResultFingerprint: str | None
    featureFlagSnapshot: tuple[tuple[str, bool], ...]
    inputMeasurementCount: int
    canonicalMeasurementKeys: tuple[str, ...]
    excludedMeasurementKeys: tuple[str, ...]
    warnings: tuple[str, ...]
    provenance: tuple[Provenance, ...]
    trainingEligible: bool
    integrityHash: str

    def __post_init__(self) -> None:
        if self.manifestSchemaVersion != MANIFEST_SCHEMA_VERSION:
            raise ValueError("unsupported evidence manifest version")
        if self.operatingMode != OperatingMode.OFFLINE_RESEARCH.value:
            raise ValueError("manifest is restricted to OFFLINE_RESEARCH")
        if self.datasetClassification != DatasetClassification.SYNTHETIC_RESEARCH.value:
            raise ValueError("manifest is restricted to SYNTHETIC_RESEARCH")
        if (
            self.privacyClassification
            != PrivacyClassification.SYNTHETIC_NO_PERSONAL_DATA.value
        ):
            raise ValueError("unknown privacy classification fails closed")
        if (
            self.consentClassification
            != ConsentClassification.NOT_REQUIRED_SYNTHETIC.value
        ):
            raise ValueError("unknown consent classification fails closed")
        if self.trainingEligible:
            raise ValueError("evidence manifests cannot authorize training")
        if self.providerIdentity and not re.fullmatch(
            r"[A-Z0-9_]{2,32}", self.providerIdentity
        ):
            raise ValueError("provider identity must be an opaque provider code")
        if any(
            key not in CANONICAL_MEASUREMENTS for key in self.canonicalMeasurementKeys
        ):
            raise ValueError("manifest contains an unknown canonical key")
        assert_safe_metadata(self.to_dict())
        if (
            self.integrityHash != "pending"
            and self.integrityHash != self.calculate_integrity_hash()
        ):
            raise ValueError("evidence manifest integrity hash mismatch")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["featureFlagSnapshot"] = dict(self.featureFlagSnapshot)
        return json.loads(json.dumps(value))

    def integrity_payload(self) -> dict[str, Any]:
        payload = self.to_dict()
        # createdAt is audit timing and manifestId is derived; excluding both makes
        # identical normalized evidence and contract versions reproducible.
        for key in ("createdAt", "manifestId", "integrityHash"):
            payload.pop(key)
        return payload

    def calculate_integrity_hash(self) -> str:
        return deterministic_hash(self.integrity_payload())

    @property
    def fingerprint(self) -> str:
        return self.integrityHash


def normalized_measurement_payload(
    evidence: NormalizedScanEvidence,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in evidence.measurements:
        try:
            key = resolve_measurement_key(item.sourceKey)
            value = (
                None
                if item.value is None
                else normalize_value(item.value, item.unit, key)
            )
            rows.append(
                {
                    "canonicalKey": key,
                    "value": value,
                    "unit": CANONICAL_MEASUREMENTS[key][2],
                }
            )
        except ValueError:
            rows.append({"sourceKey": item.sourceKey, "excluded": True})
    return sorted(
        rows, key=lambda row: str(row.get("canonicalKey", row.get("sourceKey")))
    )


def build_evidence_manifest(
    evidence: NormalizedScanEvidence,
    created_at: str,
    *,
    provider_code: str | None = None,
    provider_result_fingerprint: str | None = None,
    feature_flags: dict[str, bool] | None = None,
) -> EvidenceManifestV1:
    if evidence.datasetClassification is not DatasetClassification.SYNTHETIC_RESEARCH:
        raise ValueError("only SYNTHETIC_RESEARCH evidence is permitted")
    normalized = normalized_measurement_payload(evidence)
    canonical = tuple(
        sorted(
            {str(row["canonicalKey"]) for row in normalized if "canonicalKey" in row}
        )
    )
    excluded = tuple(
        sorted({str(row["sourceKey"]) for row in normalized if row.get("excluded")})
    )
    source_fingerprint = deterministic_hash(
        {
            "schemaVersion": evidence.schemaVersion,
            "evidenceReference": evidence.evidenceReference,
            "measurements": [asdict(item) for item in evidence.measurements],
            "provenance": [asdict(item) for item in evidence.provenance],
        }
    )
    base = EvidenceManifestV1(
        "pending",
        MANIFEST_SCHEMA_VERSION,
        created_at,
        OperatingMode.OFFLINE_RESEARCH.value,
        DatasetClassification.SYNTHETIC_RESEARCH.value,
        PrivacyClassification.SYNTHETIC_NO_PERSONAL_DATA.value,
        ConsentClassification.NOT_REQUIRED_SYNTHETIC.value,
        "SYNTHETIC_NORMALIZED_SCAN",
        source_fingerprint,
        deterministic_hash({"measurements": normalized}),
        NORMALIZATION_VERSION,
        MEASUREMENT_SCHEMA_VERSION,
        TAXONOMY_VERSION,
        ADAPTER_CONTRACT_VERSION,
        REQUEST_SCHEMA_VERSION,
        CONTRACT_VERSION,
        COMPARISON_VERSION,
        ENGINE_VERSION,
        provider_code,
        provider_result_fingerprint,
        tuple(sorted((feature_flags or {"offlineResearchOnly": True}).items())),
        len(evidence.measurements),
        canonical,
        excluded,
        tuple(sorted(evidence.warnings)),
        evidence.provenance,
        False,
        "pending",
    )
    integrity = base.calculate_integrity_hash()
    return replace(
        base,
        manifestId=f"manifest:{integrity.split(':', 1)[1]}",
        integrityHash=integrity,
    )
