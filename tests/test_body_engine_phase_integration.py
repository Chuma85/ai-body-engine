from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_body_engine.contracts.body_engine_result_v1 import (
    BodyEngineResultV1,
    OperatingMode,
    TAXONOMY_VERSION,
)
from ai_body_engine.integration.compatibility import (
    ACTIVE_OPERATING_MODES,
    compatibility_document,
)
from ai_body_engine.offline_evaluation.evaluator import evaluate_manifest
from ai_body_engine.offline_evaluation.manifest import (
    EvaluationManifest,
    ManifestValidationError,
    deterministic_hash,
    integrity_payload,
    load_manifest,
)
from ai_body_engine.release_candidate.packaging import (
    AcceptancePolicy,
    compare_candidate,
    generate_acceptance_evidence_bundle,
)
from ai_body_engine.service.shadow_boundary import (
    BoundaryError,
    EXECUTABLE_MODES,
    FailureCategory,
    ShadowExecutionService,
    parse_request,
)


FIXTURE = Path("tests/fixtures/offline_evaluation/approved_manifest.json")
COMPATIBILITY = Path("docs/tailormade-body-engine-compatibility-v1.json")


def test_offline_research_is_the_only_active_and_default_mode():
    default = ShadowExecutionService.execute.__defaults__
    assert default and default[-1] is OperatingMode.OFFLINE_RESEARCH
    assert ACTIVE_OPERATING_MODES == ("OFFLINE_RESEARCH",)
    assert OperatingMode.HYBRID not in EXECUTABLE_MODES
    assert OperatingMode.PRIMARY not in EXECUTABLE_MODES


def test_assisted_review_authority_is_human_and_noncanonical():
    fields = BodyEngineResultV1.__dataclass_fields__
    assert fields["requiresHumanDecision"].default is True
    assert fields["canonicalEffect"].default is False
    assert fields["customerVisible"].default is False


def test_incompatible_taxonomy_and_release_contracts_fail_closed():
    request = {
        "requestId": "request:integration",
        "tailorMadeScanReference": "scan:integration",
        "authorizationClassification": "TAILORMADE_SHADOW_EXPLICIT",
        "permittedPurpose": "SHADOW_COMPARISON",
        "environment": "LOCAL_TEST",
        "taxonomyVersion": "incompatible-taxonomy/2.0.0",
        "evidenceVersion": "normalized-evidence:1",
        "evidence": [],
        "requestTimestamp": datetime.now(timezone.utc).isoformat(),
        "idempotencyKey": "idem:integration",
    }
    with pytest.raises(BoundaryError) as caught:
        parse_request(request, datetime.now(timezone.utc))
    assert caught.value.category == FailureCategory.UNSUPPORTED_TAXONOMY

    evaluation = json.loads(FIXTURE.read_text(encoding="utf-8"))
    evaluation["taxonomyVersion"] = "incompatible-taxonomy/2.0.0"
    evaluation["integrityHash"] = deterministic_hash(integrity_payload(evaluation))
    with pytest.raises(ManifestValidationError, match="taxonomy mismatch"):
        EvaluationManifest.from_dict(evaluation)

    metrics = {
        "overallMaeCm": 1.0,
        "criticalMeasurementMaeCm": {},
        "measurementCoverage": 1.0,
    }
    latency = {"p95Ms": 100}
    current = SimpleNamespace(
        payload={
            "engineVersion": "current",
            "taxonomyVersion": TAXONOMY_VERSION,
            "contractVersion": "body-engine-result/1.0.0",
            "performanceMetrics": metrics,
            "latencyMetrics": latency,
        }
    )
    candidate = SimpleNamespace(
        payload={
            "engineVersion": "candidate",
            "taxonomyVersion": "wrong",
            "contractVersion": "wrong",
            "performanceMetrics": metrics,
            "latencyMetrics": latency,
        }
    )
    comparison = compare_candidate(
        candidate, current, AcceptancePolicy("integration/1", 1, 1, (), 0, 0, 0)
    )
    assert comparison["taxonomyCompatible"] is False
    assert comparison["contractCompatible"] is False


def test_synthetic_evaluation_and_release_packaging_have_no_runtime_authority():
    report = evaluate_manifest(load_manifest(FIXTURE))
    assert report["operatingMode"] == "OFFLINE_RESEARCH"
    assert report["acceptanceGate"]["autoPromoted"] is False
    assert report["acceptanceGate"]["runtimeModeChanged"] is False

    release_payload = {
        "engineVersion": "candidate",
        "modelVersion": "candidate-model",
        "taxonomyVersion": TAXONOMY_VERSION,
        "contractVersion": "body-engine-result/1.0.0",
        "sourceCommit": "abcdef1",
        "buildIdentifier": "build:integration",
        "manifestHash": "sha256:" + "0" * 64,
        "trainingDatasetLineage": [],
        "evaluationDatasetVersions": [],
        "calibrationDatasetVersion": "calibration:none",
        "supportedMeasurementKeys": [],
        "unsupportedMeasurementKeys": [],
        "approvedInputRequirements": [],
        "knownLimitations": ["INTEGRATION_FIXTURE_ONLY"],
        "performanceMetrics": {
            "independentSampleCount": 0,
            "measurementCoverage": 0,
            "overallMaeCm": 0,
            "criticalMeasurementMaeCm": {},
            "confidenceCalibrated": False,
            "confidenceCalibrationError": 0,
        },
        "subgroupMetrics": {},
        "failureRates": {"TOTAL": 0},
        "abstentionRates": {"TOTAL": 1},
        "latencyMetrics": {"p50Ms": 0, "p95Ms": 0, "p99Ms": 0},
        "securityScanStatus": "NOT_RUN",
        "dependencyScanStatus": "NOT_RUN",
        "reproducibilityStatus": "NOT_RUN",
        "rollbackArtifact": {
            "version": "none",
            "artifactHash": "sha256:" + "0" * 64,
            "available": False,
        },
        "approvalReferences": [],
    }
    validation = {
        "requestedRecommendation": "SHADOW_ONLY",
        "effectiveRecommendation": "INSUFFICIENT_EVIDENCE",
    }
    bundle = generate_acceptance_evidence_bundle(
        SimpleNamespace(payload=release_payload), validation, {}, {}
    )
    assert bundle["candidateOnly"] is True
    assert bundle["operatingMode"] == "OFFLINE_RESEARCH"
    assert (
        bundle["autoPromoted"]
        is bundle["runtimeModeChanged"]
        is bundle["deployed"]
        is False
    )
    assert bundle["trainingEligible"] is False


def test_authoritative_compatibility_document_is_deterministic_and_schema_aligned():
    committed = json.loads(COMPATIBILITY.read_text(encoding="utf-8"))
    assert committed == compatibility_document()
    assert committed["taxonomyVersion"] == TAXONOMY_VERSION
    assert committed["authority"] == {
        "canonicalEffect": False,
        "customerVisible": False,
        "trainingEligible": False,
        "requiresHumanDecision": True,
        "autoPromoted": False,
        "runtimeModeChanged": False,
        "deployed": False,
    }
    result_schema = json.loads(
        Path("schemas/body-engine-result-v1.schema.json").read_text()
    )
    request_schema = json.loads(
        Path("schemas/body-engine-request-v1.schema.json").read_text()
    )
    evidence_schema = json.loads(
        Path("schemas/evidence-manifest-v1.schema.json").read_text()
    )
    assert result_schema["properties"]["taxonomyVersion"]["const"] == TAXONOMY_VERSION
    assert request_schema["properties"]["taxonomyVersion"]["const"] == TAXONOMY_VERSION
    assert evidence_schema["properties"]["taxonomyVersion"]["const"] == TAXONOMY_VERSION
