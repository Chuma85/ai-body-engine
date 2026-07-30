"""Authenticated, transport-independent Phase 7A SHADOW execution boundary.

This module deliberately has no public route or cloud transport.  Credentials are
validated by an adapter and never become part of the request contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import re
from threading import Lock
from time import monotonic
from typing import Any, Callable, Protocol
from uuid import uuid4

from ai_body_engine.contracts.body_engine_result_v1 import (
    CANONICAL_MEASUREMENTS,
    CONTRACT_VERSION,
    BodyEngineResultV1,
    Confidence,
    ContractValidationError,
    DatasetClassification,
    Measurement,
    MeasurementStatus,
    OperatingMode,
    Provenance,
    ValidationStatus,
    resolve_measurement_key,
)

TAXONOMY_VERSION = "canonical-measurement/1.0.0"
ENGINE_VERSION = "phase-7a-shadow-boundary/1.0.0"
FIXTURE_MODEL_VERSION = "deterministic-synthetic-fixture/1.0.0"
MAX_REQUEST_BYTES = 32_768
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8192
MAX_REQUEST_AGE_SECONDS = 300
SUPPORTED_CONTENT_TYPE = "application/json"
EXECUTABLE_MODES = {OperatingMode.OFFLINE_RESEARCH, OperatingMode.SHADOW}
REQUEST_FIELDS = {
    "requestId", "tailorMadeScanReference", "authorizationClassification",
    "permittedPurpose", "environment", "taxonomyVersion", "heightCm",
    "bodyCategory", "evidence", "requestTimestamp", "idempotencyKey",
    "requestedMeasurements",
}
EVIDENCE_FIELDS = {
    "role", "kind", "reference", "mediaType", "sizeBytes", "width",
    "height", "expiresAt", "integritySha256", "sourceConfidence",
}
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{2,127}")
PRIVATE_REFERENCE = re.compile(r"(?:fixture|private|derived):[A-Za-z0-9][A-Za-z0-9._:/-]{2,190}")
ALLOWED_AUTH = {"TAILORMADE_SHADOW_EXPLICIT"}
ALLOWED_PURPOSE = {"SHADOW_COMPARISON"}
ALLOWED_ENVIRONMENTS = {"LOCAL_TEST", "DEVELOPMENT", "STAGING"}
ALLOWED_MEDIA = {"image/jpeg", "image/png", "application/vnd.body-landmarks+json"}


class FailureCategory:
    INVALID_AUTHORIZATION = "INVALID_AUTHORIZATION"
    EXPIRED_REQUEST = "EXPIRED_REQUEST"
    REPLAYED_REQUEST = "REPLAYED_REQUEST"
    INVALID_IMAGE_REFERENCE = "INVALID_IMAGE_REFERENCE"
    MISSING_FRONT_IMAGE = "MISSING_FRONT_IMAGE"
    MISSING_SIDE_IMAGE = "MISSING_SIDE_IMAGE"
    UNSUPPORTED_TAXONOMY = "UNSUPPORTED_TAXONOMY"
    UNSUPPORTED_MEASUREMENT = "UNSUPPORTED_MEASUREMENT"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    MODEL_TIMEOUT = "MODEL_TIMEOUT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    LOW_CONFIDENCE_OUTPUT = "LOW_CONFIDENCE_OUTPUT"
    INTERNAL_EXECUTION_FAILURE = "INTERNAL_EXECUTION_FAILURE"
    INVALID_REQUEST = "INVALID_REQUEST"


class BoundaryError(ValueError):
    def __init__(self, category: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.category = category
        self.public_message = message
        self.status_code = status_code

    def to_dict(self, request_id: str | None = None) -> dict[str, Any]:
        return {"status": "FAILURE", "failure": {"category": self.category,
                "message": self.public_message, "retryable": self.status_code >= 500},
                "requestId": request_id}


@dataclass(frozen=True)
class CallerContext:
    caller_id: str
    caller_classification: str
    authenticated: bool
    permissions: frozenset[str]


@dataclass(frozen=True)
class EvidenceReference:
    role: str
    kind: str
    reference: str
    media_type: str
    size_bytes: int
    width: int
    height: int
    expires_at: datetime | None
    source_confidence: float


@dataclass(frozen=True)
class ShadowRequest:
    request_id: str
    scan_reference: str
    authorization: str
    purpose: str
    environment: str
    taxonomy_version: str
    height_cm: float | None
    body_category: str | None
    evidence: tuple[EvidenceReference, ...]
    request_timestamp: datetime
    idempotency_key: str
    requested_measurements: tuple[str, ...]


@dataclass(frozen=True)
class AuditRecord:
    requestId: str
    executionId: str
    callerClassification: str
    operatingMode: str
    environment: str
    status: str
    modelVersion: str
    taxonomyVersion: str
    durationMs: int
    measurementCount: int
    warningCount: int
    failureCategory: str | None


class AuditSink(Protocol):
    def record(self, record: AuditRecord) -> None: ...


class FixtureExecutor:
    """Deterministic, non-personal executor; not a production model."""
    model_version = FIXTURE_MODEL_VERSION
    dataset_lineage = "SYNTHETIC_RESEARCH"

    def execute(self, request: ShadowRequest, now: datetime) -> tuple[Measurement, ...]:
        keys = request.requested_measurements or ("CHEST", "WAIST", "HIP", "INSEAM")
        seed = int(sha256(request.scan_reference.encode("utf-8")).hexdigest()[:8], 16)
        values = {"CHEST": 88 + seed % 20, "WAIST": 70 + seed % 18,
                  "HIP": 92 + seed % 16, "INSEAM": 72 + seed % 14,
                  "HEIGHT": request.height_cm}
        provenance = Provenance("SYNTHETIC_FIXTURE", "fixture:phase7a", True,
                                _iso(now), "1")
        output = []
        for key in keys:
            value = values.get(key)
            if value is None:
                continue
            definition = CANONICAL_MEASUREMENTS[key]
            confidence = Confidence(0.62, "MEDIUM", ("deterministic synthetic fixture",),
                                    ("not real-world validated",))
            output.append(Measurement(key, definition[0], float(value), definition[2],
                MeasurementStatus.DERIVED, confidence, ("synthetic fixture rule",),
                definition[1], (provenance,), self.model_version,
                ("SYNTHETIC_FIXTURE_ONLY",), ValidationStatus.NEEDS_REVIEW))
        return tuple(output)


class InMemoryIdempotencyStore:
    def __init__(self) -> None:
        self._lock = Lock()
        self._items: dict[tuple[str, str], tuple[str, BodyEngineResultV1]] = {}

    def lookup(self, caller: str, key: str, fingerprint: str) -> BodyEngineResultV1 | None:
        with self._lock:
            item = self._items.get((caller, key))
            if item is None:
                return None
            if item[0] != fingerprint:
                raise BoundaryError(FailureCategory.REPLAYED_REQUEST,
                                    "Idempotency key was already used for a different request.", status_code=409)
            return item[1]

    def save(self, caller: str, key: str, fingerprint: str, result: BodyEngineResultV1) -> None:
        with self._lock:
            self._items[(caller, key)] = (fingerprint, result)


class ShadowExecutionService:
    def __init__(self, *, executor: Any | None = None, audit_sink: AuditSink | None = None,
                 clock: Callable[[], datetime] | None = None) -> None:
        self.executor = executor or FixtureExecutor()
        self.audit_sink = audit_sink
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.idempotency = InMemoryIdempotencyStore()

    def execute(self, request: ShadowRequest, caller: CallerContext,
                mode: OperatingMode = OperatingMode.OFFLINE_RESEARCH) -> BodyEngineResultV1:
        started_clock = monotonic()
        now = self.clock()
        _authorize(request, caller, mode, now)
        fingerprint = _fingerprint(request)
        prior = self.idempotency.lookup(caller.caller_id, request.idempotency_key, fingerprint)
        if prior is not None:
            return prior
        execution_id = f"exec:{uuid4().hex}"
        measurements = self.executor.execute(request, now)
        if not measurements:
            raise BoundaryError(FailureCategory.INSUFFICIENT_EVIDENCE,
                                "Authorized evidence was insufficient for requested measurements.", status_code=422)
        completed = self.clock()
        duration = max(0, int((monotonic() - started_clock) * 1000))
        provenance = Provenance("SYNTHETIC_FIXTURE", "fixture:phase7a", True,
                                _iso(completed), "1")
        global_confidence = Confidence(min(m.confidence.score for m in measurements), "MEDIUM",
                                       ("minimum measurement confidence",),
                                       ("synthetic fixture; comparison only",))
        warnings = ("COMPARISON_ONLY", "SYNTHETIC_FIXTURE_ONLY", "NOT_PRODUCTION_VALIDATED")
        result = BodyEngineResultV1(CONTRACT_VERSION, ENGINE_VERSION,
            self.executor.model_version, execution_id, request.scan_reference, mode,
            _iso(now), _iso(completed), duration, measurements, global_confidence,
            warnings, None, DatasetClassification.SYNTHETIC_RESEARCH, False,
            (provenance,), requestId=request.request_id, executionId=execution_id,
            taxonomyVersion=TAXONOMY_VERSION, status="SUCCESS",
            diagnostics={"executorType": "FIXTURE", "datasetLineageCategory": self.executor.dataset_lineage,
                         "canonicalAuthority": False},
            inputEvidenceSummary={"evidenceCount": len(request.evidence),
                                  "roles": sorted(e.role for e in request.evidence),
                                  "referenceKinds": sorted({e.kind for e in request.evidence})},
            canonicalEffect=False, customerVisible=False)
        self.idempotency.save(caller.caller_id, request.idempotency_key, fingerprint, result)
        if self.audit_sink:
            self.audit_sink.record(AuditRecord(request.request_id, execution_id,
                caller.caller_classification, mode.value, request.environment, "SUCCESS",
                self.executor.model_version, TAXONOMY_VERSION, duration,
                len(measurements), len(warnings), None))
        return result


class LocalAuthenticatedAdapter:
    """Local test transport. A future private transport should enforce equivalent checks."""
    def __init__(self, service: ShadowExecutionService) -> None:
        self.service = service

    def handle(self, body: bytes, content_type: str, caller: CallerContext,
               mode: OperatingMode = OperatingMode.OFFLINE_RESEARCH) -> dict[str, Any]:
        if content_type != SUPPORTED_CONTENT_TYPE:
            raise BoundaryError(FailureCategory.INVALID_REQUEST, "Content-Type must be application/json.", status_code=415)
        if len(body) > MAX_REQUEST_BYTES:
            raise BoundaryError(FailureCategory.INVALID_REQUEST, "Request exceeds the maximum allowed size.", status_code=413)
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise BoundaryError(FailureCategory.INVALID_REQUEST, "Request body is not valid JSON.") from None
        request = parse_request(payload, self.service.clock())
        return self.service.execute(request, caller, mode).to_dict()


def parse_request(payload: Any, now: datetime) -> ShadowRequest:
    if not isinstance(payload, dict) or set(payload) - REQUEST_FIELDS:
        raise BoundaryError(FailureCategory.INVALID_REQUEST, "Request contains unknown fields.")
    required = REQUEST_FIELDS - {"heightCm", "bodyCategory", "requestedMeasurements"}
    if not required <= set(payload):
        raise BoundaryError(FailureCategory.INVALID_REQUEST, "Request is missing required fields.")
    request_id = _safe_id(payload["requestId"], "requestId")
    scan_reference = _safe_id(payload["tailorMadeScanReference"], "TailorMade scan reference")
    timestamp = _timestamp(payload["requestTimestamp"], FailureCategory.EXPIRED_REQUEST)
    if abs((now - timestamp).total_seconds()) > MAX_REQUEST_AGE_SECONDS:
        raise BoundaryError(FailureCategory.EXPIRED_REQUEST, "Request timestamp is outside the permitted window.", status_code=401)
    if payload["taxonomyVersion"] != TAXONOMY_VERSION:
        raise BoundaryError(FailureCategory.UNSUPPORTED_TAXONOMY, "Taxonomy version is unsupported.", status_code=422)
    measurements = []
    for item in payload.get("requestedMeasurements", []):
        try:
            key = resolve_measurement_key(str(item))
        except ContractValidationError:
            raise BoundaryError(FailureCategory.UNSUPPORTED_MEASUREMENT,
                                "Requested measurement is unknown or ambiguous.", status_code=422) from None
        measurements.append(key)
    evidence = tuple(_parse_evidence(item, now) for item in payload["evidence"])
    roles = {item.role for item in evidence}
    if "FRONT" not in roles:
        raise BoundaryError(FailureCategory.MISSING_FRONT_IMAGE, "Front evidence is required.", status_code=422)
    if "SIDE" not in roles:
        raise BoundaryError(FailureCategory.MISSING_SIDE_IMAGE, "Side evidence is required.", status_code=422)
    if len(evidence) != 2:
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Exactly one front and one side evidence item are allowed.", status_code=422)
    height = payload.get("heightCm")
    if height is not None and (not isinstance(height, (int, float)) or not math.isfinite(height) or not 50 <= height <= 260):
        raise BoundaryError(FailureCategory.INVALID_REQUEST, "Authorized height is outside supported bounds.")
    return ShadowRequest(request_id, scan_reference, str(payload["authorizationClassification"]),
        str(payload["permittedPurpose"]), str(payload["environment"]), TAXONOMY_VERSION,
        float(height) if height is not None else None, payload.get("bodyCategory"), evidence,
        timestamp, _safe_id(payload["idempotencyKey"], "idempotencyKey"), tuple(measurements))


def _parse_evidence(payload: Any, now: datetime) -> EvidenceReference:
    if not isinstance(payload, dict) or set(payload) - EVIDENCE_FIELDS:
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Evidence contains unknown fields.", status_code=422)
    required = EVIDENCE_FIELDS - {"expiresAt", "integritySha256"}
    if not required <= set(payload) or payload["role"] not in {"FRONT", "SIDE"}:
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Evidence role or fields are invalid.", status_code=422)
    if payload["kind"] not in {"LOCAL_FIXTURE", "PRIVATE_SIGNED_REFERENCE", "DERIVED_FEATURES"}:
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Evidence kind is unsupported.", status_code=422)
    reference = str(payload["reference"])
    if not PRIVATE_REFERENCE.fullmatch(reference) or reference.startswith(("http:", "https:")):
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Evidence reference must be an opaque private reference.", status_code=422)
    if payload["mediaType"] not in ALLOWED_MEDIA:
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Evidence media type is unsupported.", status_code=422)
    try:
        size, width, height = int(payload["sizeBytes"]), int(payload["width"]), int(payload["height"])
        confidence = float(payload["sourceConfidence"])
    except (TypeError, ValueError):
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Evidence metadata is malformed.", status_code=422) from None
    if not 0 < size <= MAX_IMAGE_BYTES or not 0 < width <= MAX_IMAGE_DIMENSION or not 0 < height <= MAX_IMAGE_DIMENSION or not 0 <= confidence <= 1:
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Evidence limits or confidence are invalid.", status_code=422)
    expires = _timestamp(payload["expiresAt"], FailureCategory.INVALID_IMAGE_REFERENCE) if payload.get("expiresAt") else None
    if payload["kind"] == "PRIVATE_SIGNED_REFERENCE" and (expires is None or expires <= now):
        raise BoundaryError(FailureCategory.INVALID_IMAGE_REFERENCE, "Private evidence reference is expired.", status_code=422)
    return EvidenceReference(payload["role"], payload["kind"], reference, payload["mediaType"],
                             size, width, height, expires, confidence)


def _authorize(request: ShadowRequest, caller: CallerContext, mode: OperatingMode, now: datetime) -> None:
    if mode not in EXECUTABLE_MODES:
        raise BoundaryError(FailureCategory.INVALID_AUTHORIZATION, "Requested operating mode is disabled.", status_code=403)
    if not caller.authenticated or "body-engine:shadow:execute" not in caller.permissions:
        raise BoundaryError(FailureCategory.INVALID_AUTHORIZATION, "Caller is not authorized for SHADOW execution.", status_code=403)
    if request.authorization not in ALLOWED_AUTH or request.purpose not in ALLOWED_PURPOSE or request.environment not in ALLOWED_ENVIRONMENTS:
        raise BoundaryError(FailureCategory.INVALID_AUTHORIZATION, "Request authorization or purpose is not permitted.", status_code=403)


def _safe_id(value: Any, label: str) -> str:
    text = str(value)
    if not SAFE_ID.fullmatch(text):
        raise BoundaryError(FailureCategory.INVALID_REQUEST, f"{label} must be an opaque identifier.")
    return text


def _timestamp(value: Any, category: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError
        return parsed.astimezone(timezone.utc)
    except ValueError:
        raise BoundaryError(category, "Timestamp must be an RFC 3339 UTC timestamp.") from None


def _fingerprint(request: ShadowRequest) -> str:
    safe = {"requestId": request.request_id, "scanReference": request.scan_reference,
            "timestamp": _iso(request.request_timestamp), "taxonomy": request.taxonomy_version,
            "measurements": request.requested_measurements,
            "evidence": [(e.role, e.kind, e.media_type, e.size_bytes, e.width, e.height) for e in request.evidence]}
    return sha256(json.dumps(safe, sort_keys=True).encode("utf-8")).hexdigest()


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
