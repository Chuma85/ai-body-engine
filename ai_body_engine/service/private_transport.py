"""Disabled private transport primitives with durable scoped idempotency.

This module exposes no route and reads no environment variables.  An application must
explicitly construct ``PrivateTransportBoundary(enabled=True, ...)`` with a verifier
and a database connection factory.  The repository uses portable SQL supported by
SQLite for local tests; the matching PostgreSQL DDL lives under ``schemas/migrations``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hmac
import json
import logging
import sqlite3
from time import monotonic
from typing import Callable, Protocol
from uuid import uuid4

from ai_body_engine.contracts.body_engine_result_v1 import OperatingMode
from ai_body_engine.service.shadow_boundary import (
    BoundaryError,
    CallerContext,
    FailureCategory,
    IDEMPOTENCY_RETENTION_SECONDS,
    LocalAuthenticatedAdapter,
    MAX_SUPPORTED_RETRY_WINDOW_SECONDS,
    SAFE_ID,
    ShadowExecutionService,
    parse_request,
    transport_request_fingerprint,
)

LOGGER = logging.getLogger("ai_body_engine.private_transport")
REQUIRED_SCOPE = "body-engine:shadow:execute"


@dataclass(frozen=True)
class VerifiedIdentity:
    caller_id: str
    tenant_id: str
    account_id: str
    scopes: frozenset[str]
    authenticated_at: datetime
    expires_at: datetime


class AuthenticationVerifier(Protocol):
    """Provider-independent credential verifier; implementations must verify signatures."""

    def verify(self, credential: str, now: datetime) -> VerifiedIdentity: ...


@dataclass(frozen=True)
class ExecutionClaim:
    execution_id: str
    replayed: bool
    retry_window_open: bool
    result: dict | None = None
    latest_attempt_status: str | None = None
    failure_category: str | None = None
    failure_status_code: int | None = None


class DurableIdempotencyRepository:
    """Atomic caller/tenant/account/key claims backed by a local durable database."""

    def __init__(self, connect: Callable[[], sqlite3.Connection]) -> None:
        self._connect = connect

    def migrate(self) -> None:
        with self._connection() as db:
            db.executescript(_SQLITE_SCHEMA)

    def claim(
        self,
        identity: VerifiedIdentity,
        key: str,
        fingerprint: str,
        now: datetime,
    ) -> ExecutionClaim:
        now_text = _iso(now)
        retry_end = _iso(now + timedelta(seconds=MAX_SUPPORTED_RETRY_WINDOW_SECONDS))
        expires = _iso(now + timedelta(seconds=IDEMPOTENCY_RETENTION_SECONDS))
        scope = (identity.caller_id, identity.tenant_id, identity.account_id, key)
        db = self._connection()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """SELECT execution_id, transport_fingerprint,
                          retry_window_ends_at, expires_at, result_json,
                          (SELECT status FROM private_transport_attempt a
                            WHERE a.execution_id=private_transport_idempotency.execution_id
                            ORDER BY attempt_number DESC LIMIT 1),
                          failure_category, failure_status_code
                     FROM private_transport_idempotency
                    WHERE authenticated_caller=? AND tenant_id=?
                      AND account_id=? AND idempotency_key=?""",
                scope,
            ).fetchone()
            if row and row[3] <= now_text:
                db.execute(
                    """DELETE FROM private_transport_idempotency
                        WHERE authenticated_caller=? AND tenant_id=?
                          AND account_id=? AND idempotency_key=?""",
                    scope,
                )
                row = None
            if row:
                if not hmac.compare_digest(row[1], fingerprint):
                    raise BoundaryError(
                        FailureCategory.REPLAYED_REQUEST,
                        "Idempotency key was already used for a different request.",
                        status_code=409,
                    )
                db.execute(
                    """UPDATE private_transport_idempotency SET last_seen_at=?
                        WHERE authenticated_caller=? AND tenant_id=?
                          AND account_id=? AND idempotency_key=?""",
                    (now_text, *scope),
                )
                db.commit()
                result = json.loads(row[4]) if row[4] is not None else None
                return ExecutionClaim(
                    row[0], True, row[2] > now_text, result, row[5], row[6], row[7]
                )
            execution_id = f"exec:{uuid4().hex}"
            db.execute(
                """INSERT INTO private_transport_idempotency
                   (authenticated_caller, tenant_id, account_id, idempotency_key,
                    transport_fingerprint, execution_id, retry_window_ends_at,
                    expires_at, created_at, last_seen_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (*scope, fingerprint, execution_id, retry_end, expires, now_text, now_text),
            )
            db.commit()
            return ExecutionClaim(execution_id, False, True)
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def create_attempt(self, execution_id: str, now: datetime) -> int:
        db = self._connection()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """SELECT retry_window_ends_at, expires_at
                     FROM private_transport_idempotency WHERE execution_id=?""",
                (execution_id,),
            ).fetchone()
            now_text = _iso(now)
            if not row or row[0] <= now_text or row[1] <= now_text:
                raise BoundaryError(
                    FailureCategory.EXPIRED_REQUEST,
                    "The retry window is closed.",
                    status_code=409,
                )
            number = db.execute(
                "SELECT COALESCE(MAX(attempt_number), 0) + 1 FROM private_transport_attempt WHERE execution_id=?",
                (execution_id,),
            ).fetchone()[0]
            db.execute(
                """INSERT INTO private_transport_attempt
                   (execution_id, attempt_number, status, started_at)
                   VALUES (?, ?, 'STARTED', ?)""",
                (execution_id, number, now_text),
            )
            db.commit()
            return int(number)
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def finish_attempt(self, execution_id: str, number: int, status: str) -> None:
        if status not in {"SUCCEEDED", "FAILED"}:
            raise ValueError("attempt status is invalid")
        with self._connection() as db:
            updated = db.execute(
                """UPDATE private_transport_attempt SET status=?
                    WHERE execution_id=? AND attempt_number=? AND status='STARTED'""",
                (status, execution_id, number),
            ).rowcount
            if updated != 1:
                raise RuntimeError("attempt transition was not applied")

    def publish_result(self, execution_id: str, number: int, result: dict) -> None:
        """Atomically commit the immutable result and successful attempt state."""
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        db = self._connection()
        try:
            db.execute("BEGIN IMMEDIATE")
            updated = db.execute(
                """UPDATE private_transport_attempt SET status='SUCCEEDED'
                    WHERE execution_id=? AND attempt_number=? AND status='STARTED'""",
                (execution_id, number),
            ).rowcount
            if updated != 1:
                raise RuntimeError("attempt transition was not applied")
            db.execute(
                """UPDATE private_transport_idempotency SET result_json=?
                    WHERE execution_id=? AND result_json IS NULL""",
                (encoded, execution_id),
            )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def publish_failure(self, execution_id: str, number: int, error: BoundaryError) -> None:
        """Persist only a bounded code/status; never persist messages or payloads."""
        db = self._connection()
        try:
            db.execute("BEGIN IMMEDIATE")
            updated = db.execute(
                """UPDATE private_transport_attempt SET status='FAILED'
                    WHERE execution_id=? AND attempt_number=? AND status='STARTED'""",
                (execution_id, number),
            ).rowcount
            if updated != 1:
                raise RuntimeError("attempt transition was not applied")
            db.execute(
                """UPDATE private_transport_idempotency
                       SET failure_category=?, failure_status_code=?
                     WHERE execution_id=?""",
                (error.category, error.status_code, execution_id),
            )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _connection(self) -> sqlite3.Connection:
        db = self._connect()
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        return db


class PrivateTransportBoundary:
    """Explicitly gated authentication/authorization and idempotency boundary."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        verifier: AuthenticationVerifier | None = None,
        repository: DurableIdempotencyRepository | None = None,
        service: ShadowExecutionService | None = None,
    ) -> None:
        self.enabled = enabled
        self.verifier = verifier
        self.repository = repository
        self.service = service or ShadowExecutionService()

    def handle(self, body: bytes, content_type: str, credential: str | None) -> dict:
        if not self.enabled or self.verifier is None or self.repository is None:
            raise BoundaryError(
                FailureCategory.INVALID_AUTHORIZATION,
                "Private transport is unavailable.",
                status_code=404,
            )
        now = self.service.clock()
        identity = self._authenticate(credential, now)
        # Parse only after authentication; no scoped record is queried before authorization.
        adapter = LocalAuthenticatedAdapter(self.service)
        if content_type != "application/json" or len(body) > 32_768:
            return adapter.handle(body, content_type, _caller(identity))
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return adapter.handle(body, content_type, _caller(identity))
        request = parse_request(payload, now)
        caller = _caller(identity)
        fingerprint = transport_request_fingerprint(
            request, caller, OperatingMode.SHADOW, self.service.executor.model_version
        )
        claim = self.repository.claim(identity, request.idempotency_key, fingerprint, now)
        if claim.result is not None:
            return claim.result
        if claim.failure_category and (claim.failure_status_code or 500) < 500:
            raise BoundaryError(
                claim.failure_category,
                "The prior request failed deterministically.",
                status_code=claim.failure_status_code or 400,
            )
        if claim.replayed and claim.latest_attempt_status in {"STARTED", None}:
            return {
                "status": "PENDING",
                "requestId": request.request_id,
                "executionId": claim.execution_id,
            }
        if claim.replayed and not claim.retry_window_open:
            raise BoundaryError(
                FailureCategory.EXPIRED_REQUEST,
                "The retry window is closed.",
                status_code=409,
            )
        attempt = self.repository.create_attempt(claim.execution_id, now)
        try:
            # The current executor remains synthetic/local. The durable execution ID is
            # authoritative, so invoke exactly once without the legacy in-memory store.
            result = self.service._execute_once(  # noqa: SLF001
                request, caller, OperatingMode.SHADOW, claim.execution_id, monotonic(), now
            )
            response = result.to_dict()
            self.repository.publish_result(claim.execution_id, attempt, response)
            return response
        except BoundaryError as error:
            self.repository.publish_failure(claim.execution_id, attempt, error)
            LOGGER.warning("private transport attempt failed", extra={"category": "execution"})
            raise
        except Exception:
            internal_error = BoundaryError(
                FailureCategory.INTERNAL_EXECUTION_FAILURE,
                "Execution failed.",
                status_code=500,
            )
            self.repository.publish_failure(claim.execution_id, attempt, internal_error)
            LOGGER.warning("private transport attempt failed", extra={"category": "execution"})
            raise internal_error from None

    def _authenticate(self, credential: str | None, now: datetime) -> VerifiedIdentity:
        if not credential:
            raise _auth_error(401)
        try:
            identity = self.verifier.verify(credential, now)  # type: ignore[union-attr]
        except Exception:
            raise _auth_error(401) from None
        values = (identity.caller_id, identity.tenant_id, identity.account_id)
        if (
            identity.expires_at <= now
            or identity.authenticated_at > now
            or REQUIRED_SCOPE not in identity.scopes
            or any(not SAFE_ID.fullmatch(value) for value in values)
        ):
            raise _auth_error(403)
        return identity


def _caller(identity: VerifiedIdentity) -> CallerContext:
    return CallerContext(
        identity.caller_id,
        "TAILORMADE_PRIVATE_VERIFIED",
        True,
        identity.scopes,
        identity.tenant_id,
        identity.account_id,
    )


def _auth_error(status: int) -> BoundaryError:
    return BoundaryError(
        FailureCategory.INVALID_AUTHORIZATION,
        "Authentication or authorization failed.",
        status_code=status,
    )


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS private_transport_idempotency (
  authenticated_caller TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  account_id TEXT NOT NULL,
  idempotency_key TEXT NOT NULL,
  transport_fingerprint TEXT NOT NULL,
  execution_id TEXT NOT NULL UNIQUE,
  retry_window_ends_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL,
  last_seen_at TEXT NOT NULL,
  result_json TEXT,
  failure_category TEXT,
  failure_status_code INTEGER,
  PRIMARY KEY (authenticated_caller, tenant_id, account_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS private_transport_expiry_idx
  ON private_transport_idempotency(expires_at);
CREATE TABLE IF NOT EXISTS private_transport_attempt (
  execution_id TEXT NOT NULL REFERENCES private_transport_idempotency(execution_id)
    ON DELETE RESTRICT,
  attempt_number INTEGER NOT NULL CHECK (attempt_number > 0),
  status TEXT NOT NULL CHECK (status IN ('STARTED', 'SUCCEEDED', 'FAILED')),
  started_at TEXT NOT NULL,
  PRIMARY KEY (execution_id, attempt_number)
);
"""
