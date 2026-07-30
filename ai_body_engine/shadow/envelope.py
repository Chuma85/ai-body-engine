from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
from typing import Any

from ai_body_engine.contracts.body_engine_result_v1 import BodyEngineResultV1

from .evaluator import ShadowComparisonResult
from .manifest import EvidenceManifestV1
from .request import BodyEngineRequestV1
from .serializer import deterministic_hash


ENVELOPE_SCHEMA_VERSION = "shadow-execution-envelope/1.0.0"


class ExecutionStatus(str, Enum):
    CREATED = "CREATED"
    VALIDATED = "VALIDATED"
    EVALUATED = "EVALUATED"
    COMPARED = "COMPARED"
    COMPLETED = "COMPLETED"
    FAILED_VALIDATION = "FAILED_VALIDATION"
    FAILED_ENGINE = "FAILED_ENGINE"
    FAILED_COMPARISON = "FAILED_COMPARISON"
    QUARANTINED = "QUARANTINED"


@dataclass(frozen=True)
class ShadowExecutionEnvelopeV1:
    envelopeId: str
    envelopeSchemaVersion: str
    evidenceManifest: EvidenceManifestV1
    request: BodyEngineRequestV1
    result: BodyEngineResultV1 | None
    comparison: ShadowComparisonResult | None
    executionStatus: ExecutionStatus
    startedAt: str
    completedAt: str | None
    durationMs: int | None
    warnings: tuple[str, ...]
    failureMetadata: dict[str, str] | None
    requestFingerprint: str
    resultFingerprint: str | None
    comparisonFingerprint: str | None
    envelopeIntegrityHash: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["executionStatus"] = self.executionStatus.value
        if self.result:
            payload["result"] = self.result.to_dict()
        if self.comparison:
            payload["comparison"] = self.comparison.to_dict()
        return json.loads(json.dumps(payload))

    def integrity_payload(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload.pop("envelopeIntegrityHash")
        payload.pop("envelopeId")
        return payload

    def verify_integrity(self) -> bool:
        return self.envelopeIntegrityHash == deterministic_hash(
            self.integrity_payload()
        )


def build_completed_envelope(
    manifest: EvidenceManifestV1,
    request: BodyEngineRequestV1,
    result: BodyEngineResultV1,
    comparison: ShadowComparisonResult,
    started_at: str,
    completed_at: str,
    duration_ms: int,
) -> ShadowExecutionEnvelopeV1:
    if request.evidenceManifestFingerprint != manifest.fingerprint:
        raise ValueError("request does not reference the exact manifest")
    result_fingerprint = deterministic_hash(result.to_dict())
    base = ShadowExecutionEnvelopeV1(
        "pending",
        ENVELOPE_SCHEMA_VERSION,
        manifest,
        request,
        result,
        comparison,
        ExecutionStatus.COMPLETED,
        started_at,
        completed_at,
        duration_ms,
        tuple(sorted(set(comparison.mappingWarnings + comparison.taxonomyWarnings))),
        None,
        request.requestFingerprint,
        result_fingerprint,
        comparison.comparisonFingerprint,
        "pending",
    )
    integrity = deterministic_hash(base.integrity_payload())
    return ShadowExecutionEnvelopeV1(
        f"envelope:{integrity.split(':', 1)[1]}",
        **{
            k: v
            for k, v in base.__dict__.items()
            if k not in {"envelopeId", "envelopeIntegrityHash"}
        },
        envelopeIntegrityHash=integrity,
    )
