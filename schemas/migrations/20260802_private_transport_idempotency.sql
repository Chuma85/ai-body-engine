-- Additive PostgreSQL migration. No production execution is authorized by this file.
CREATE TABLE body_engine_private_transport_idempotency (
    authenticated_caller text NOT NULL,
    tenant_id text NOT NULL,
    account_id text NOT NULL,
    idempotency_key text NOT NULL,
    transport_fingerprint text NOT NULL CHECK (transport_fingerprint ~ '^sha256:[a-f0-9]{64}$'),
    execution_id text NOT NULL UNIQUE,
    retry_window_ends_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL,
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_seen_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    result_json jsonb,
    failure_category text,
    failure_status_code integer,
    PRIMARY KEY (authenticated_caller, tenant_id, account_id, idempotency_key),
    CHECK (retry_window_ends_at > created_at),
    CHECK (expires_at > retry_window_ends_at)
);

CREATE INDEX body_engine_private_transport_expiry_idx
    ON body_engine_private_transport_idempotency (expires_at);

CREATE TABLE body_engine_private_transport_attempt (
    execution_id text NOT NULL REFERENCES body_engine_private_transport_idempotency(execution_id) ON DELETE RESTRICT,
    attempt_number integer NOT NULL CHECK (attempt_number > 0),
    status text NOT NULL CHECK (status IN ('STARTED', 'SUCCEEDED', 'FAILED')),
    started_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (execution_id, attempt_number)
);
