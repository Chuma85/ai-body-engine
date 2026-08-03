from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import sqlite3
from threading import Barrier

import pytest

from ai_body_engine.service.private_transport import (
    DurableIdempotencyRepository,
    PrivateTransportBoundary,
    VerifiedIdentity,
)
from ai_body_engine.service.shadow_boundary import BoundaryError, FailureCategory, ShadowExecutionService


NOW = datetime(2026, 8, 2, 16, 0, tzinfo=timezone.utc)


def request(**changes):
    value = {
        "requestId": "request:private-001",
        "tailorMadeScanReference": "scan:synthetic-private",
        "authorizationClassification": "TAILORMADE_SHADOW_EXPLICIT",
        "permittedPurpose": "SHADOW_COMPARISON",
        "environment": "LOCAL_TEST",
        "taxonomyVersion": "canonical-measurement/1.0.0",
        "evidenceVersion": "normalized-evidence:1",
        "requestTimestamp": "2026-08-02T16:00:00Z",
        "idempotencyKey": "idem:private-001",
        "evidence": [
            {
                "role": role,
                "kind": "LOCAL_FIXTURE",
                "reference": f"fixture:private-{role.lower()}",
                "mediaType": "image/png",
                "sizeBytes": 100,
                "width": 64,
                "height": 128,
                "sourceConfidence": 1.0,
            }
            for role in ("FRONT", "SIDE")
        ],
    }
    value.update(changes)
    return value


class Verifier:
    def __init__(self, identity=None, error=None):
        self.identity = identity or identity_for()
        self.error = error

    def verify(self, credential, now):
        assert credential == "synthetic-credential"
        if self.error:
            raise self.error
        return self.identity


def identity_for(**changes):
    values = {
        "caller_id": "caller:tailormade-local",
        "tenant_id": "tenant:synthetic",
        "account_id": "account:synthetic",
        "scopes": frozenset({"body-engine:shadow:execute"}),
        "authenticated_at": NOW - timedelta(seconds=1),
        "expires_at": NOW + timedelta(minutes=5),
    }
    values.update(changes)
    return VerifiedIdentity(**values)


def repository(path):
    repo = DurableIdempotencyRepository(lambda: sqlite3.connect(path, timeout=10))
    repo.migrate()
    return repo


def boundary(path, verifier=None, enabled=True):
    return PrivateTransportBoundary(
        enabled=enabled,
        verifier=verifier or Verifier(),
        repository=repository(path),
        service=ShadowExecutionService(clock=lambda: NOW),
    )


def send(instance, payload=None, credential="synthetic-credential"):
    return instance.handle(
        json.dumps(payload or request()).encode(), "application/json", credential
    )


def test_disabled_by_default_and_missing_configuration_fail_closed(tmp_path):
    for instance in (PrivateTransportBoundary(), boundary(tmp_path / "a.db", enabled=False)):
        with pytest.raises(BoundaryError) as caught:
            send(instance)
        assert caught.value.status_code == 404


@pytest.mark.parametrize(
    "credential,verifier,status",
    [
        (None, Verifier(), 401),
        ("synthetic-credential", Verifier(error=ValueError("token secret")), 401),
        ("synthetic-credential", Verifier(identity_for(expires_at=NOW)), 403),
        ("synthetic-credential", Verifier(identity_for(scopes=frozenset())), 403),
        ("synthetic-credential", Verifier(identity_for(tenant_id="bad tenant")), 403),
    ],
)
def test_authentication_failures_are_sanitized(tmp_path, credential, verifier, status):
    with pytest.raises(BoundaryError) as caught:
        send(boundary(tmp_path / "auth.db", verifier), credential=credential)
    assert caught.value.status_code == status
    assert caught.value.public_message == "Authentication or authorization failed."
    assert "token" not in json.dumps(caught.value.to_dict()).lower()


def test_first_request_replay_changed_payload_and_scope_isolation(tmp_path):
    path = tmp_path / "idempotency.db"
    first = send(boundary(path))
    replay = send(boundary(path), request(requestId="request:private-002"))
    assert replay["executionId"] == first["executionId"]
    with pytest.raises(BoundaryError) as conflict:
        send(boundary(path), request(evidenceVersion="normalized-evidence:2"))
    assert conflict.value.status_code == 409
    other = boundary(path, Verifier(identity_for(account_id="account:other")))
    assert send(other)["executionId"] != first["executionId"]


def test_database_concurrency_creates_one_logical_execution(tmp_path):
    path = tmp_path / "race.db"
    repo = repository(path)
    identity = identity_for()
    gate = Barrier(8)

    def claim(_):
        gate.wait()
        return repo.claim(identity, "idem:race", "sha256:" + "a" * 64, NOW)

    with ThreadPoolExecutor(max_workers=8) as pool:
        claims = list(pool.map(claim, range(8)))
    assert len({item.execution_id for item in claims}) == 1
    assert sum(not item.replayed for item in claims) == 1
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM private_transport_idempotency").fetchone()[0] == 1


def test_attempts_are_distinct_result_is_stable_and_rollback_is_clean(tmp_path):
    path = tmp_path / "attempt.db"
    repo = repository(path)
    claim = repo.claim(identity_for(), "idem:attempt", "sha256:" + "b" * 64, NOW)
    first = repo.create_attempt(claim.execution_id, NOW)
    repo.finish_attempt(claim.execution_id, first, "FAILED")
    second = repo.create_attempt(claim.execution_id, NOW + timedelta(seconds=1))
    result = {"status": "SUCCESS", "executionId": claim.execution_id}
    repo.publish_result(claim.execution_id, second, result)
    replay = repo.claim(identity_for(), "idem:attempt", "sha256:" + "b" * 64, NOW)
    assert (first, second) == (1, 2)
    assert replay.result == result
    with pytest.raises(BoundaryError):
        repo.claim(identity_for(), "idem:attempt", "sha256:" + "c" * 64, NOW)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM private_transport_attempt").fetchone()[0] == 2


def test_retry_and_retention_boundaries(tmp_path):
    repo = repository(tmp_path / "windows.db")
    identity = identity_for()
    claim = repo.claim(identity, "idem:window", "sha256:" + "d" * 64, NOW)
    assert repo.claim(identity, "idem:window", "sha256:" + "d" * 64, NOW + timedelta(seconds=3599)).retry_window_open
    assert not repo.claim(identity, "idem:window", "sha256:" + "d" * 64, NOW + timedelta(seconds=3600)).retry_window_open
    with pytest.raises(BoundaryError):
        repo.create_attempt(claim.execution_id, NOW + timedelta(seconds=3600))
    replacement = repo.claim(identity, "idem:window", "sha256:" + "e" * 64, NOW + timedelta(seconds=86400))
    assert replacement.execution_id != claim.execution_id
