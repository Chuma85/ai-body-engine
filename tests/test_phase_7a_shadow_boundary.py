from datetime import datetime, timedelta, timezone
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from ai_body_engine.contracts.body_engine_result_v1 import OperatingMode
from ai_body_engine.service.shadow_boundary import (
    AuditRecord,
    BoundaryError,
    CallerContext,
    FailureCategory,
    FixtureExecutor,
    InMemoryIdempotencyStore,
    LocalAuthenticatedAdapter,
    ShadowExecutionService,
    canonical_transport_payload,
    parse_request,
    transport_request_fingerprint,
)


NOW = datetime(2026, 7, 30, 12, 0, tzinfo=timezone.utc)


class AuditCollector:
    def __init__(self):
        self.records: list[AuditRecord] = []

    def record(self, record: AuditRecord) -> None:
        self.records.append(record)


def caller(**changes):
    values = {
        "caller_id": "tailormade:test-adapter",
        "caller_classification": "TAILORMADE_SERVICE",
        "authenticated": True,
        "permissions": frozenset({"body-engine:shadow:execute"}),
    }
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
        "evidenceVersion": "normalized-evidence:1",
        "heightCm": 172.0,
        "requestTimestamp": "2026-07-30T12:00:00Z",
        "idempotencyKey": "idem:phase7a-001",
        "requestedMeasurements": ["CHEST", "WAIST", "HIP", "INSEAM"],
        "evidence": [
            {
                "role": role,
                "kind": "LOCAL_FIXTURE",
                "reference": f"fixture:synthetic-{role.lower()}",
                "mediaType": "image/png",
                "sizeBytes": 1024,
                "width": 256,
                "height": 512,
                "sourceConfidence": 1.0,
            }
            for role in ("FRONT", "SIDE")
        ],
    }
    value.update(changes)
    return value


def adapter(audit=None):
    return LocalAuthenticatedAdapter(
        ShadowExecutionService(audit_sink=audit, clock=lambda: NOW)
    )


def send(instance, body=None, *, mode=OperatingMode.OFFLINE_RESEARCH, auth=None):
    return instance.handle(
        json.dumps(body or payload()).encode(),
        "application/json",
        auth or caller(),
        mode,
    )


def test_offline_research_is_default_and_shadow_is_explicitly_authorized():
    boundary = adapter()
    assert send(boundary)["operatingMode"] == "OFFLINE_RESEARCH"
    result = send(
        boundary,
        payload(idempotencyKey="idem:phase7a-shadow"),
        mode=OperatingMode.SHADOW,
    )
    assert result["operatingMode"] == "SHADOW"
    assert (
        result["canonicalEffect"]
        is result["customerVisible"]
        is result["trainingEligible"]
        is False
    )
    assert result["diagnostics"]["canonicalAuthority"] is False


@pytest.mark.parametrize(
    "mode",
    [
        OperatingMode.ASSISTED_REVIEW,
        OperatingMode.HYBRID,
        OperatingMode.PRIMARY,
        OperatingMode.FALLBACK,
    ],
)
def test_unsupported_modes_fail_closed(mode):
    with pytest.raises(BoundaryError, match="disabled") as caught:
        send(adapter(), mode=mode)
    assert caught.value.category == FailureCategory.INVALID_AUTHORIZATION


@pytest.mark.parametrize(
    "key", ["provider_magic_girth", "shoulder_cm", "sleeve_cm", "trouser_length_cm"]
)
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


@pytest.mark.parametrize(
    "mutation,category",
    [
        ({"evidence": []}, FailureCategory.MISSING_FRONT_IMAGE),
        ({"evidence": [payload()["evidence"][0]]}, FailureCategory.MISSING_SIDE_IMAGE),
        (
            {
                "evidence": [
                    dict(
                        payload()["evidence"][0],
                        reference="https://public.example/a.jpg",
                    ),
                    payload()["evidence"][1],
                ]
            },
            FailureCategory.INVALID_IMAGE_REFERENCE,
        ),
        (
            {
                "evidence": [
                    dict(payload()["evidence"][0], sizeBytes=20_000_000),
                    payload()["evidence"][1],
                ]
            },
            FailureCategory.INVALID_IMAGE_REFERENCE,
        ),
    ],
)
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
    duplicate = payload(
        evidence=[
            payload()["evidence"][0],
            dict(payload()["evidence"][1], role="FRONT"),
        ]
    )
    with pytest.raises(BoundaryError) as caught:
        send(adapter(), duplicate)
    assert caught.value.category == FailureCategory.MISSING_SIDE_IMAGE


def test_transport_fingerprint_is_canonical_versioned_and_privacy_safe():
    request = parse_request(payload(), NOW)
    auth = caller()
    first = transport_request_fingerprint(
        request, auth, OperatingMode.SHADOW, "model:1"
    )
    reordered = parse_request(
        payload(
            evidence=list(reversed(payload()["evidence"])),
            requestedMeasurements=list(reversed(payload()["requestedMeasurements"])),
        ),
        NOW,
    )
    assert first == transport_request_fingerprint(
        reordered, auth, OperatingMode.SHADOW, "model:1"
    )
    assert first.startswith("sha256:") and len(first) == 71
    canonical = canonical_transport_payload(
        request, auth, OperatingMode.SHADOW, "model:1"
    )
    serialized = json.dumps(canonical, sort_keys=True)
    assert canonical["schemaVersion"] == "shadow-execution-request/1.1.0"
    assert canonical["authorizationPolicyVersion"]
    assert canonical["engineVersion"] and canonical["modelVersion"] == "model:1"
    assert "idempotencyKey" not in serialized and "requestTimestamp" not in serialized
    assert "token" not in serialized.lower() and "credential" not in serialized.lower()


def test_concurrent_duplicates_create_one_execution_and_one_attempt():
    boundary = adapter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: send(boundary), range(8)))
    assert len({item["executionId"] for item in results}) == 1
    attempts = boundary.service.idempotency.attempts(
        caller(), payload()["idempotencyKey"]
    )
    assert [(item.attempt_number, item.status) for item in attempts] == [
        (1, "SUCCEEDED")
    ]


def test_evidence_version_payload_and_authorized_scope_are_isolated():
    boundary = adapter()
    first = send(boundary)
    for changed in (
        payload(evidenceVersion="normalized-evidence:2"),
        payload(
            evidence=[
                dict(payload()["evidence"][0], reference="fixture:changed-front"),
                payload()["evidence"][1],
            ]
        ),
        payload(
            evidence=[
                dict(payload()["evidence"][0], integritySha256="a" * 64),
                payload()["evidence"][1],
            ]
        ),
    ):
        with pytest.raises(BoundaryError) as caught:
            send(boundary, changed)
        assert caught.value.status_code == 409
    other = send(
        boundary, auth=caller(tenant_id="tenant:other", account_scope="account:other")
    )
    assert other["executionId"] != first["executionId"]


def test_same_semantic_payload_with_new_delivery_metadata_reuses_execution():
    boundary = adapter()
    first = send(boundary)
    replay = payload(
        requestId="request:phase7a-002", requestTimestamp="2026-07-30T12:00:01Z"
    )
    assert send(boundary, replay)["executionId"] == first["executionId"]


def test_deterministic_failure_is_replayed_without_another_attempt():
    class EmptyExecutor:
        model_version = "empty-fixture/1"
        dataset_lineage = "SYNTHETIC_RESEARCH"
        calls = 0

        def execute(self, request, now):
            self.calls += 1
            return ()

    executor = EmptyExecutor()
    boundary = LocalAuthenticatedAdapter(
        ShadowExecutionService(executor=executor, clock=lambda: NOW)
    )
    for _ in range(2):
        with pytest.raises(BoundaryError) as caught:
            send(boundary)
        assert caught.value.status_code == 422
    assert executor.calls == 1
    assert (
        len(
            boundary.service.idempotency.attempts(caller(), payload()["idempotencyKey"])
        )
        == 1
    )


def test_retryable_failure_adds_attempt_under_same_execution():
    class TransientExecutor:
        model_version = "transient-fixture/1"
        dataset_lineage = "SYNTHETIC_RESEARCH"
        calls = 0

        def execute(self, request, now):
            self.calls += 1
            if self.calls == 1:
                raise BoundaryError(
                    FailureCategory.MODEL_TIMEOUT, "Synthetic timeout.", status_code=504
                )
            return FixtureExecutor().execute(request, now)

    service = ShadowExecutionService(executor=TransientExecutor(), clock=lambda: NOW)
    boundary = LocalAuthenticatedAdapter(service)
    with pytest.raises(BoundaryError):
        send(boundary)
    result = send(boundary)
    attempts = service.idempotency.attempts(caller(), payload()["idempotencyKey"])
    assert [item.attempt_number for item in attempts] == [1, 2]
    assert len({item.execution_id for item in attempts}) == 1
    assert result["executionId"] == attempts[0].execution_id


def test_expired_idempotency_entry_creates_new_execution():
    request = parse_request(payload(), NOW)
    service = ShadowExecutionService(clock=lambda: NOW)
    first = service.execute(request, caller())
    later = NOW + timedelta(days=1, seconds=1)
    service.clock = lambda: later
    second = service.execute(request, caller())
    assert second.executionId != first.executionId


def test_retention_must_exceed_supported_retry_window():
    with pytest.raises(ValueError, match="exceed"):
        InMemoryIdempotencyStore(retention_seconds=3600)
