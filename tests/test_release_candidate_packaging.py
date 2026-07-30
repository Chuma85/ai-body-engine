from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from ai_body_engine.contracts.body_engine_result_v1 import CANONICAL_MEASUREMENTS
from ai_body_engine.offline_evaluation.manifest import deterministic_hash
from ai_body_engine.release_candidate.manifest import (
    RELEASE_MANIFEST_VERSION,
    ReleaseManifest,
    ReleaseManifestError,
    signed_manifest,
)
from ai_body_engine.release_candidate.packaging import (
    AcceptancePolicy,
    compare_candidate,
    generate_acceptance_evidence_bundle,
    reproduce_fixture_inference,
    validate_candidate,
    verify_artifact_hashes,
)


def sha(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def payload(**changes):
    supported = ["CHEST", "WAIST", "HIP"]
    value = {
        "manifestVersion": RELEASE_MANIFEST_VERSION,
        "engineVersion": "abe-rc/10b.1",
        "modelVersion": "model-rc/10b.1",
        "taxonomyVersion": "canonical-measurement/1.0.0",
        "contractVersion": "body-engine-result/1.0.0",
        "sourceCommit": "abcdef1234567",
        "buildIdentifier": "build:phase10b-001",
        "modelArtifactHash": sha(b"model"),
        "dependencyLockHash": sha(b"lock"),
        "inferenceConfigurationHash": sha(b"config"),
        "trainingDatasetLineage": [
            {
                "datasetVersion": "train:v1",
                "lineageHash": sha(b"lineage"),
                "authorizationClassification": "SYNTHETIC_RESEARCH",
            }
        ],
        "evaluationDatasetVersions": ["eval:v1"],
        "calibrationDatasetVersion": "calibration:v1",
        "supportedMeasurementKeys": supported,
        "unsupportedMeasurementKeys": sorted(
            set(CANONICAL_MEASUREMENTS) - set(supported)
        ),
        "approvedInputRequirements": ["FRONT_AND_SIDE_VIEWS", "VALID_BODY_ORIENTATION"],
        "knownLimitations": ["SYNTHETIC_ONLY", "LIMITED_POSE_COVERAGE"],
        "performanceMetrics": {
            "independentSampleCount": 100,
            "measurementCoverage": 1.0,
            "overallMaeCm": 1.2,
            "criticalMeasurementMaeCm": {"CHEST": 1.1, "WAIST": 1.2},
            "confidenceCalibrated": True,
            "confidenceCalibrationError": 0.03,
        },
        "subgroupMetrics": {"HEIGHT_BAND_MID_MAE_CM": 1.2},
        "failureRates": {"TOTAL": 0.01, "QUALITY_GATE": 0.005},
        "abstentionRates": {"TOTAL": 0.02, "LOW_CONFIDENCE": 0.01},
        "latencyMetrics": {"p50Ms": 100, "p95Ms": 200, "p99Ms": 250},
        "securityScanStatus": "PASS",
        "dependencyScanStatus": "PASS",
        "reproducibilityStatus": "PASS",
        "rollbackArtifact": {
            "version": "model-approved/v1",
            "artifactHash": sha(b"rollback"),
            "available": True,
        },
        "releaseRecommendation": "ASSISTED_REVIEW_CANDIDATE",
        "approvalReferences": [],
        "fixtureInference": {
            "fixtureVersion": "fixture:v1",
            "inputHash": deterministic_hash({"height": 170}),
            "expectedOutputHash": deterministic_hash({"CHEST": 100.0}),
        },
    }
    value.update(changes)
    return signed_manifest(value)


def manifest(**changes) -> ReleaseManifest:
    return ReleaseManifest.from_dict(payload(**changes))


POLICY = AcceptancePolicy(
    "tailormade-policy/test", 30, 0.8, ("CHEST", "WAIST"), 0.2, 0.2, 50
)


def test_valid_candidate_and_fixture_reproduction():
    candidate = manifest()
    validation = validate_candidate(candidate, POLICY)
    reproduction = reproduce_fixture_inference(
        candidate, {"height": 170}, lambda _: {"CHEST": 100.0}
    )
    assert validation["validCandidate"] is True
    assert validation["effectiveRecommendation"] == "ASSISTED_REVIEW_CANDIDATE"
    assert (
        reproduction["deterministic"]
        and reproduction["inputVerified"]
        and reproduction["outputVerified"]
    )


def test_artifact_hash_mismatch(tmp_path: Path):
    files = {}
    for key, content in {
        "modelArtifact": b"wrong",
        "dependencyLock": b"lock",
        "inferenceConfiguration": b"config",
        "rollbackArtifact": b"rollback",
    }.items():
        path = tmp_path / key
        path.write_bytes(content)
        files[key] = path
    result = verify_artifact_hashes(manifest(), files)
    assert result["modelArtifactHash"] is False
    assert all(value for key, value in result.items() if key != "modelArtifactHash")
    bundle = generate_acceptance_evidence_bundle(
        manifest(), validate_candidate(manifest(), POLICY), result, {}
    )
    assert bundle["recommendation"]["effective"] == "REJECTED"
    assert bundle["validation"]["packagingEvidenceIssues"] == [
        "ARTIFACT_HASH_MISMATCH:modelArtifactHash"
    ]


def test_missing_lineage_is_rejected():
    with pytest.raises(ReleaseManifestError, match="trainingDatasetLineage"):
        manifest(trainingDatasetLineage=[])


def test_insufficient_sample_count():
    metrics = deepcopy(payload()["performanceMetrics"])
    metrics["independentSampleCount"] = 2
    assert (
        "INSUFFICIENT_SAMPLE_COUNT"
        in validate_candidate(manifest(performanceMetrics=metrics), POLICY)["issues"]
    )


def test_critical_measurement_regression():
    current = manifest()
    metrics = deepcopy(payload()["performanceMetrics"])
    metrics["criticalMeasurementMaeCm"]["CHEST"] = 2.0
    comparison = compare_candidate(
        manifest(performanceMetrics=metrics), current, POLICY
    )
    assert any(
        item["code"] == "CRITICAL_MEASUREMENT_REGRESSION"
        for item in comparison["regressions"]
    )


def test_latency_regression():
    comparison = compare_candidate(
        manifest(latencyMetrics={"p50Ms": 100, "p95Ms": 300, "p99Ms": 350}),
        manifest(),
        POLICY,
    )
    assert any(
        item["code"] == "P95_LATENCY_REGRESSION" for item in comparison["regressions"]
    )


def test_taxonomy_and_contract_incompatibility():
    current = manifest()
    taxonomy = compare_candidate(
        manifest(taxonomyVersion="canonical-measurement/2.0.0"), current, POLICY
    )
    contract = compare_candidate(
        manifest(contractVersion="body-engine-result/2.0.0"), current, POLICY
    )
    assert taxonomy["taxonomyCompatible"] is False
    assert contract["contractCompatible"] is False


def test_unsupported_primary_recommendation_is_rejected():
    metrics = deepcopy(payload()["performanceMetrics"])
    metrics["confidenceCalibrated"] = False
    candidate = manifest(
        performanceMetrics=metrics,
        releaseRecommendation="PRIMARY_CANDIDATE",
        rollbackArtifact={
            "version": "model-approved/v1",
            "artifactHash": sha(b"rollback"),
            "available": False,
        },
    )
    validation = validate_candidate(candidate, POLICY, manifest())
    assert validation["effectiveRecommendation"] == "REJECTED"
    assert any(
        item.startswith("PRIMARY_BLOCKED:UNCALIBRATED_CONFIDENCE")
        for item in validation["issues"]
    )
    assert any(
        item.startswith("PRIMARY_BLOCKED:ROLLBACK_ARTIFACT_UNAVAILABLE")
        for item in validation["issues"]
    )


def test_evidence_bundle_is_deterministic_and_candidate_only():
    candidate = manifest()
    validation = validate_candidate(candidate, POLICY)
    reproduction = reproduce_fixture_inference(
        candidate, {"height": 170}, lambda _: {"CHEST": 100.0}
    )
    first = generate_acceptance_evidence_bundle(
        candidate, validation, {"modelArtifactHash": True}, reproduction
    )
    second = generate_acceptance_evidence_bundle(
        candidate, validation, {"modelArtifactHash": True}, reproduction
    )
    assert first == second
    assert first["candidateOnly"] is True and first["autoPromoted"] is False
    assert first["operatingMode"] == "OFFLINE_RESEARCH" and first["deployed"] is False
    assert (
        first["trainingEligible"] is False
        and first["requiresTailorMadeApproval"] is True
    )
    manifest_schema = json.loads(
        Path("schemas/body-engine-release-manifest-v1.schema.json").read_text()
    )
    bundle_schema = json.loads(
        Path("schemas/tailormade-acceptance-evidence-bundle-v1.schema.json").read_text()
    )
    Draft202012Validator(manifest_schema).validate(candidate.payload)
    Draft202012Validator(bundle_schema).validate(first)


@pytest.mark.parametrize(
    "key", ["email", "phone", "name", "credential", "apiKey", "rawImage"]
)
def test_manifest_rejects_secrets_and_personal_data(key):
    value = payload()
    value["subgroupMetrics"] = {key: 1.0}
    value = signed_manifest(value)
    with pytest.raises(
        (ReleaseManifestError, ValueError), match="prohibited privacy field"
    ):
        ReleaseManifest.from_dict(value)
