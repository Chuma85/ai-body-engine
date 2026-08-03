from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai_body_engine.contracts.body_engine_result_v1 import (
    AbstainReason,
    CONTRACT_VERSION,
    OperatingMode,
    TAXONOMY_VERSION,
)
from ai_body_engine.offline_evaluation.manifest import deterministic_hash
from ai_body_engine.service.shadow_boundary import (
    ALLOWED_AUTH,
    ALLOWED_ENVIRONMENTS,
    ALLOWED_PURPOSE,
    FailureCategory,
    IDEMPOTENCY_RETENTION_SECONDS,
    MAX_SUPPORTED_RETRY_WINDOW_SECONDS,
    TRANSPORT_SCHEMA_VERSION,
)
from ai_body_engine.shadow.manifest import REQUEST_SCHEMA_VERSION


COMPATIBILITY_VERSION = "tailormade-body-engine-compatibility/1.0.0"
RESULT_SCHEMA_VERSION = "body-engine-result-v1.schema.json"
EXECUTION_REQUEST_SCHEMA_VERSION = "shadow-execution-request-v1.schema.json"
ACTIVE_OPERATING_MODES = (OperatingMode.OFFLINE_RESEARCH.value,)
DECLARED_OPERATING_MODES = tuple(mode.value for mode in OperatingMode)
PRIVACY_EXCLUSIONS = (
    "CREDENTIALS",
    "SECRETS",
    "AUTH_TOKENS",
    "API_KEYS",
    "RAW_IMAGE_BYTES",
    "PUBLIC_OR_SIGNED_URLS",
    "LOCAL_FILESYSTEM_PATHS",
    "RAW_PROVIDER_PAYLOADS",
    "DIRECT_PERSONAL_IDENTIFIERS",
    "PRODUCTION_IDENTIFIERS",
)


def compatibility_payload() -> dict[str, Any]:
    failure_codes = tuple(
        value
        for name, value in vars(FailureCategory).items()
        if name.isupper() and isinstance(value, str)
    )
    return {
        "compatibilityVersion": COMPATIBILITY_VERSION,
        "contractVersion": CONTRACT_VERSION,
        "taxonomyVersion": TAXONOMY_VERSION,
        "resultSchemaVersion": RESULT_SCHEMA_VERSION,
        "requestSchemaVersion": REQUEST_SCHEMA_VERSION,
        "executionRequestSchemaVersion": EXECUTION_REQUEST_SCHEMA_VERSION,
        "declaredOperatingModes": list(DECLARED_OPERATING_MODES),
        "activeOperatingModes": list(ACTIVE_OPERATING_MODES),
        "defaultOperatingMode": OperatingMode.OFFLINE_RESEARCH.value,
        "requiredAuthenticationClaims": {
            "verification": "PROVIDER_INDEPENDENT_OUT_OF_BAND_CREDENTIAL_VERIFIER",
            "authenticated": True,
            "callerTenantAccountSource": "VERIFIED_IDENTITY_ONLY",
            "expiryRequired": True,
            "permission": "body-engine:shadow:execute",
            "authorizationClassification": sorted(ALLOWED_AUTH),
            "permittedPurpose": sorted(ALLOWED_PURPOSE),
            "allowedEnvironments": sorted(ALLOWED_ENVIRONMENTS),
        },
        "evidenceReference": {
            "format": "^(fixture|private|derived):[A-Za-z0-9][A-Za-z0-9._:/-]{2,190}$",
            "allowedKinds": [
                "LOCAL_FIXTURE",
                "PRIVATE_SIGNED_REFERENCE",
                "DERIVED_FEATURES",
            ],
            "frontAndSideRequired": True,
            "publicUrlsAllowed": False,
        },
        "abstentionCodes": [reason.value for reason in AbstainReason],
        "failureCodes": list(failure_codes),
        "privacyExclusions": list(PRIVACY_EXCLUSIONS),
        "idempotency": {
            "required": True,
            "keyFormat": "^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$",
            "scope": "AUTHENTICATED_CALLER_TENANT_ACCOUNT_AND_KEY",
            "changedReplay": "REJECTED",
            "transportSchemaVersion": TRANSPORT_SCHEMA_VERSION,
            "retentionSeconds": IDEMPOTENCY_RETENTION_SECONDS,
            "maximumRetryWindowSeconds": MAX_SUPPORTED_RETRY_WINDOW_SECONDS,
            "evidenceVersionRequired": True,
            "storage": "DURABLE_DATABASE_ATOMIC_UNIQUE_SCOPE",
            "logicalExecution": "ONE_PER_SCOPE_AND_KEY_DURING_RETENTION",
            "attempts": "DISTINCT_APPEND_ONLY_CHILDREN",
            "resultCorrelation": "STABLE_EXECUTION_ID_ACROSS_REPLAY_AND_RETRY",
            "cleanupBoundaryEnabled": False,
        },
        "privateTransport": {
            "implemented": True,
            "enabledByDefault": False,
            "routeConfigured": False,
            "providerConfigured": False,
            "pairedLocalVerificationReady": False,
            "endToEndReady": False,
        },
        "authority": {
            "canonicalEffect": False,
            "customerVisible": False,
            "trainingEligible": False,
            "requiresHumanDecision": True,
            "autoPromoted": False,
            "runtimeModeChanged": False,
            "deployed": False,
        },
    }


def compatibility_document() -> dict[str, Any]:
    payload = compatibility_payload()
    return {**payload, "compatibilityHash": deterministic_hash(payload)}


def write_compatibility_document(destination: str | Path) -> None:
    Path(destination).write_text(
        json.dumps(
            compatibility_document(), sort_keys=True, indent=2, ensure_ascii=True
        )
        + "\n",
        encoding="utf-8",
    )
