from datetime import datetime, timezone
import json

import pytest

from ai_body_engine.contracts.body_engine_result_v1 import OperatingMode
from ai_body_engine.service.shadow_boundary import (
    AuditRecord,
    BoundaryError,
    CallerContext,
    FailureCategory,
    LocalAuthenticatedAdapter,
    ShadowExecutionService,
)


NOW = datetime(2026, 7, 30, 12, 0, tzinfo=timezone.utc)


class AuditCollector:
    def __init__(self):
        self.records: list[AuditRecord] = []

    def record(self, record: AuditRecord) -> None:
        self.records.append(record)


def caller(**changes):
    values = {"caller_id": "tailormade:test-adapter", "caller_classification": "TAILORMADE_SERVICE",
              "authenticated": True, "permissions": frozenset({"body-engine:shadow:execute"})}
    values.update(changes)
    return CallerContext(**values)


def payload(**changes):
    value = {
        "requestId": "request:phase7a-001",
        "tailorMadeScanReference": "scan:synthetic-001",
        "authorizationClassification": "TAILORMADE_SHADOW_EXPLICIT",
        "permittedPurpose": "SHADOW_COMPARISON",
        "environment": "LOCAL_TEST",
        "taxonomyVersion": "canonical-measurement/1.0.0",
        "heightCm": 172.0,
        "requestTimestamp": "2026-07-30T12:00:00Z",
        "idempotencyKey": "idem:phase7a-001",
        "requestedMeasurements": ["CHEST", "WAIST", "HIP", "INSEAM"],
        "evidence": [
            {"role": role, "kind": "LOCAL_FIXTURE", "reference": f"fixture:synthetic-{role.lower()}",
             "mediaType": "image/png", "sizeBytes": 1024, "width": 256, "height": 512,
             "sourceConfidence": 1.0}
            for role in ("FRONT", "SIDE")
        ],
    }
    value.update(changes)
    return value


def adapter(audit=None):
    return LocalAuthenticatedAdapter(ShadowExecutionService(audit_sink=audit, clock=lambda: NOW))


def send(instance, body=None, *, mode=OperatingMode.OFFLINE_RESEARCH, auth=None):
    return instance.handle(json.dumps(body or payload()).encode(), "application/json", auth or caller(), mode)


def test_offline_research_is_default_and_shadow_is_explicitly_authorized():
    boundary = adapter()
    assert send(boundary)["operatingMode"] == "OFFLINE_RESEARCH"
    result = send(boundary, payload(idempotencyKey="idem:phase7a-shadow"), mode=OperatingMode.SHADOW)
    assert result["operatingMode"] == "SHADOW"
    assert result["canonicalEffect"] is result["customerVisible"] is result["trainingEligible"] is False
    assert result["diagnostics"]["canonicalAuthority"] is False


@pytest.mark.parametrize("mode", [OperatingMode.ASSISTED_REVIEW, OperatingMode.HYBRID,
                                   OperatingMode.PRIMARY, OperatingMode.FALLBACK])
def test_unsupported_modes_fail_closed(mode):
    with pytest.raises(BoundaryError, match="disabled") as caught:
        send(adapter(), mode=mode)
    assert caught.value.category == FailureCategory.INVALID_AUTHORIZATION


@pytest.mark.parametrize("key", ["provider_magic_girth", "shoulder_cm", "sleeve_cm", "trouser_length_cm"])
def test_unknown_and_ambiguous_measurements_are_rejected(key):
    with pytest.raises(BoundaryError) as caught:
        send(adapter(), payload(requestedMeasurements=[key]))
    assert caught.value.category == FailureCategory.UNSUPPORTED_MEASUREMENT


def test_idempotent_retry_returns_same_execution_and_changed_replay_is_rejected():
    boundary = adapter()
    first = send(boundary)
    assert send(boundary)["executionId"] == first["executionId"]
    changed = payload(requestedMeasurements=["CHEST"])
    with pytest.raises(BoundaryError) as caught:
        send(boundary, changed)
    assert caught.value.category == FailureCategory.REPLAYED_REQUEST


def test_expired_and_unauthorized_requests_are_rejected():
    with pytest.raises(BoundaryError) as expired:
        send(adapter(), payload(requestTimestamp="2026-07-30T11:00:00Z"))
    assert expired.value.category == FailureCategory.EXPIRED_REQUEST
    with pytest.raises(BoundaryError) as denied:
        send(adapter(), auth=caller(authenticated=False))
    assert denied.value.category == FailureCategory.INVALID_AUTHORIZATION


@pytest.mark.parametrize("mutation,category", [
    ({"evidence": []}, FailureCategory.MISSING_FRONT_IMAGE),
    ({"evidence": [payload()["evidence"][0]]}, FailureCategory.MISSING_SIDE_IMAGE),
    ({"evidence": [dict(payload()["evidence"][0], reference="https://public.example/a.jpg"), payload()["evidence"][1]]}, FailureCategory.INVALID_IMAGE_REFERENCE),
    ({"evidence": [dict(payload()["evidence"][0], sizeBytes=20_000_000), payload()["evidence"][1]]}, FailureCategory.INVALID_IMAGE_REFERENCE),
])
def test_malformed_or_oversized_evidence_is_rejected(mutation, category):
    with pytest.raises(BoundaryError) as caught:
        send(adapter(), payload(**mutation))
    assert caught.value.category == category


def test_request_size_content_type_and_safe_errors():
    boundary = adapter()
    with pytest.raises(BoundaryError) as oversized:
        boundary.handle(b"x" * 40000, "application/json", caller())
    assert oversized.value.status_code == 413
    with pytest.raises(BoundaryError) as media:
        boundary.handle(b"{}", "text/plain", caller())
    error = media.value.to_dict("request:safe")
    serialized = json.dumps(error)
    assert "Traceback" not in serialized and "C:\\" not in serialized


def test_fixture_provenance_confidence_and_privacy_safe_audit():
    audit = AuditCollector()
    result = send(adapter(audit), mode=OperatingMode.SHADOW)
    assert result["diagnostics"]["executorType"] == "FIXTURE"
    assert result["diagnostics"]["datasetLineageCategory"] == "SYNTHETIC_RESEARCH"
    assert all(0 <= item["confidence"]["score"] <= 1 for item in result["measurements"])
    logged = json.dumps(audit.records[0].__dict__)
    assert "fixture:synthetic" not in logged and "image" not in logged.lower()
    assert "token" not in logged.lower() and "secret" not in logged.lower()


def test_unknown_fields_and_duplicate_roles_fail_closed():
    bad = payload(customerEmail="person@example.com")
    with pytest.raises(BoundaryError, match="unknown fields"):
        send(adapter(), bad)
    duplicate = payload(evidence=[payload()["evidence"][0], dict(payload()["evidence"][1], role="FRONT")])
    with pytest.raises(BoundaryError) as caught:
        send(adapter(), duplicate)
    assert caught.value.category == FailureCategory.MISSING_SIDE_IMAGE
