from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any

from ai_body_engine.contracts.body_engine_result_v1 import (
    DatasetClassification,
    OperatingMode,
)

from .evidence import NormalizedScanEvidence
from .manifest import (
    EvidenceManifestV1,
    MANIFEST_SCHEMA_VERSION,
    REQUEST_SCHEMA_VERSION,
    TAXONOMY_VERSION,
    normalized_measurement_payload,
)
from .serializer import deterministic_hash


@dataclass(frozen=True)
class BodyEngineRequestV1:
    requestSchemaVersion: str
    requestId: str
    operatingMode: str
    datasetClassification: str
    trainingEligible: bool
    evidenceManifestFingerprint: str
    evidenceManifestId: str
    sourceEvidenceFingerprint: str
    normalizedMeasurementFingerprint: str
    normalizationVersion: str
    taxonomyVersion: str
    measurements: tuple[dict[str, Any], ...]
    requestFingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))


def build_body_engine_request(
    evidence: NormalizedScanEvidence, manifest: EvidenceManifestV1
) -> BodyEngineRequestV1:
    if manifest.manifestSchemaVersion != MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported manifest version")
    if manifest.taxonomyVersion != TAXONOMY_VERSION:
        raise ValueError("manifest taxonomy version mismatch")
    if (
        manifest.trainingEligible
        or manifest.operatingMode != OperatingMode.OFFLINE_RESEARCH.value
    ):
        raise ValueError("request manifest is not offline and training-ineligible")
    normalized = normalized_measurement_payload(evidence)
    fingerprint = deterministic_hash({"measurements": normalized})
    if fingerprint != manifest.normalizedMeasurementFingerprint:
        raise ValueError("manifest measurement fingerprint mismatch")
    payload = {
        "requestSchemaVersion": REQUEST_SCHEMA_VERSION,
        "operatingMode": OperatingMode.OFFLINE_RESEARCH.value,
        "datasetClassification": DatasetClassification.SYNTHETIC_RESEARCH.value,
        "trainingEligible": False,
        "evidenceManifestFingerprint": manifest.fingerprint,
        "evidenceManifestId": manifest.manifestId,
        "sourceEvidenceFingerprint": manifest.sourceEvidenceFingerprint,
        "normalizedMeasurementFingerprint": fingerprint,
        "normalizationVersion": manifest.normalizationVersion,
        "taxonomyVersion": manifest.taxonomyVersion,
        "measurements": tuple(normalized),
    }
    request_fingerprint = deterministic_hash(payload)
    return BodyEngineRequestV1(
        REQUEST_SCHEMA_VERSION,
        f"request:{request_fingerprint.split(':', 1)[1]}",
        OperatingMode.OFFLINE_RESEARCH.value,
        DatasetClassification.SYNTHETIC_RESEARCH.value,
        False,
        manifest.fingerprint,
        manifest.manifestId,
        manifest.sourceEvidenceFingerprint,
        fingerprint,
        manifest.normalizationVersion,
        manifest.taxonomyVersion,
        tuple(normalized),
        request_fingerprint,
    )
