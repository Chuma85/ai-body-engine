from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from ai_body_engine.offline_evaluation.manifest import deterministic_hash
from .manifest import EVIDENCE_BUNDLE_VERSION, ReleaseManifest, ReleaseRecommendation


@dataclass(frozen=True)
class AcceptancePolicy:
    policyVersion: str
    minimumIndependentSampleCount: int
    minimumMeasurementCoverage: float
    criticalMeasurementKeys: tuple[str, ...]
    maximumOverallMaeRegressionCm: float
    maximumCriticalMaeRegressionCm: float
    maximumP95LatencyRegressionMs: float


def compare_candidate(
    candidate: ReleaseManifest, current: ReleaseManifest, policy: AcceptancePolicy
) -> dict[str, Any]:
    candidate_payload, current_payload = candidate.payload, current.payload
    candidate_metrics = candidate_payload["performanceMetrics"]
    current_metrics = current_payload["performanceMetrics"]
    regressions: list[dict[str, Any]] = []
    overall_delta = round(
        candidate_metrics["overallMaeCm"] - current_metrics["overallMaeCm"], 6
    )
    if overall_delta > policy.maximumOverallMaeRegressionCm:
        regressions.append(
            {"code": "OVERALL_MAE_REGRESSION", "delta": overall_delta, "unit": "CM"}
        )
    for key in policy.criticalMeasurementKeys:
        candidate_value = candidate_metrics["criticalMeasurementMaeCm"].get(key)
        current_value = current_metrics["criticalMeasurementMaeCm"].get(key)
        if candidate_value is None:
            regressions.append(
                {"code": "CRITICAL_MEASUREMENT_COVERAGE_MISSING", "measurementKey": key}
            )
        elif current_value is not None:
            delta = round(candidate_value - current_value, 6)
            if delta > policy.maximumCriticalMaeRegressionCm:
                regressions.append(
                    {
                        "code": "CRITICAL_MEASUREMENT_REGRESSION",
                        "measurementKey": key,
                        "delta": delta,
                        "unit": "CM",
                    }
                )
    latency_delta = round(
        candidate_payload["latencyMetrics"]["p95Ms"]
        - current_payload["latencyMetrics"]["p95Ms"],
        6,
    )
    if latency_delta > policy.maximumP95LatencyRegressionMs:
        regressions.append(
            {"code": "P95_LATENCY_REGRESSION", "delta": latency_delta, "unit": "MS"}
        )
    taxonomy_compatible = (
        candidate_payload["taxonomyVersion"] == current_payload["taxonomyVersion"]
    )
    contract_compatible = (
        candidate_payload["contractVersion"] == current_payload["contractVersion"]
    )
    return {
        "comparisonVersion": "body-engine-release-comparison/1.0.0",
        "currentEngineVersion": current_payload["engineVersion"],
        "candidateEngineVersion": candidate_payload["engineVersion"],
        "policy": asdict(policy),
        "taxonomyCompatible": taxonomy_compatible,
        "contractCompatible": contract_compatible,
        "regressions": regressions,
        "materialRegression": bool(regressions),
    }


def validate_candidate(
    candidate: ReleaseManifest,
    policy: AcceptancePolicy,
    current: ReleaseManifest | None = None,
) -> dict[str, Any]:
    payload = candidate.payload
    metrics = payload["performanceMetrics"]
    issues: list[str] = []
    if metrics["independentSampleCount"] < policy.minimumIndependentSampleCount:
        issues.append("INSUFFICIENT_SAMPLE_COUNT")
    if metrics["measurementCoverage"] < policy.minimumMeasurementCoverage:
        issues.append("INSUFFICIENT_MEASUREMENT_COVERAGE")
    if not payload["trainingDatasetLineage"]:
        issues.append("MISSING_TRAINING_DATASET_LINEAGE")
    if not payload["evaluationDatasetVersions"]:
        issues.append("MISSING_EVALUATION_DATASETS")
    if payload["securityScanStatus"] != "PASS":
        issues.append("SECURITY_SCAN_NOT_PASSED")
    if payload["dependencyScanStatus"] != "PASS":
        issues.append("DEPENDENCY_SCAN_NOT_PASSED")
    if payload["reproducibilityStatus"] != "PASS":
        issues.append("REPRODUCIBILITY_NOT_PASSED")
    comparison = compare_candidate(candidate, current, policy) if current else None
    if comparison:
        if not comparison["taxonomyCompatible"]:
            issues.append("TAXONOMY_INCOMPATIBLE")
        if not comparison["contractCompatible"]:
            issues.append("CONTRACT_INCOMPATIBLE")
        if comparison["materialRegression"]:
            issues.append("MATERIAL_REGRESSION")
    requested = ReleaseRecommendation(payload["releaseRecommendation"])
    primary_blocks = primary_candidate_blocks(candidate, policy, comparison)
    if requested is ReleaseRecommendation.PRIMARY_CANDIDATE and primary_blocks:
        issues.extend(f"PRIMARY_BLOCKED:{item}" for item in primary_blocks)
    effective = effective_recommendation(requested, issues)
    return {
        "validationVersion": "body-engine-release-validation/1.0.0",
        "validCandidate": not issues,
        "issues": sorted(set(issues)),
        "requestedRecommendation": requested.value,
        "effectiveRecommendation": effective.value,
        "comparison": comparison,
        "candidateOnly": True,
        "autoPromoted": False,
        "runtimeModeChanged": False,
        "deployed": False,
        "trainingTriggered": False,
    }


def primary_candidate_blocks(
    candidate: ReleaseManifest,
    policy: AcceptancePolicy,
    comparison: dict[str, Any] | None,
) -> list[str]:
    payload, blocks = candidate.payload, []
    metrics = payload["performanceMetrics"]
    missing_critical = set(policy.criticalMeasurementKeys) - set(
        metrics["criticalMeasurementMaeCm"]
    )
    missing_critical |= set(policy.criticalMeasurementKeys) - set(
        payload["supportedMeasurementKeys"]
    )
    if missing_critical:
        blocks.append("CRITICAL_MEASUREMENT_COVERAGE")
    if not metrics["confidenceCalibrated"]:
        blocks.append("UNCALIBRATED_CONFIDENCE")
    if (
        "TOTAL" not in payload["failureRates"]
        or "TOTAL" not in payload["abstentionRates"]
    ):
        blocks.append("FAILURE_OR_ABSTENTION_HANDLING")
    if (
        metrics["independentSampleCount"] < policy.minimumIndependentSampleCount
        or not payload["evaluationDatasetVersions"]
    ):
        blocks.append("INSUFFICIENT_EVALUATION_EVIDENCE")
    if comparison is None:
        blocks.extend(
            ["MATERIAL_REGRESSION_EVIDENCE", "TAXONOMY_COMPATIBILITY_EVIDENCE"]
        )
    elif comparison["materialRegression"]:
        blocks.append("MATERIAL_REGRESSION")
    if comparison and not comparison["taxonomyCompatible"]:
        blocks.append("TAXONOMY_INCOMPATIBLE")
    if not payload["rollbackArtifact"]["available"]:
        blocks.append("ROLLBACK_ARTIFACT_UNAVAILABLE")
    return blocks


def effective_recommendation(
    requested: ReleaseRecommendation, issues: list[str]
) -> ReleaseRecommendation:
    if any(
        "INCOMPATIBLE" in issue
        or "REGRESSION" in issue
        or issue.startswith("PRIMARY_BLOCKED")
        for issue in issues
    ):
        return ReleaseRecommendation.REJECTED
    if any("INSUFFICIENT" in issue or "MISSING" in issue for issue in issues):
        return ReleaseRecommendation.INSUFFICIENT_EVIDENCE
    if issues:
        return ReleaseRecommendation.REJECTED
    return requested


def verify_artifact_hashes(
    candidate: ReleaseManifest, paths: dict[str, str | Path]
) -> dict[str, bool]:
    mapping = {
        "modelArtifactHash": "modelArtifact",
        "dependencyLockHash": "dependencyLock",
        "inferenceConfigurationHash": "inferenceConfiguration",
        "rollbackArtifactHash": "rollbackArtifact",
    }
    results: dict[str, bool] = {}
    for result_key, path_key in mapping.items():
        path = Path(paths[path_key])
        actual = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        expected = (
            candidate.payload["rollbackArtifact"]["artifactHash"]
            if result_key == "rollbackArtifactHash"
            else candidate.payload[result_key]
        )
        results[result_key] = actual == expected
    return results


def reproduce_fixture_inference(
    candidate: ReleaseManifest,
    fixture: Any,
    inference: Callable[[Any], Any],
) -> dict[str, Any]:
    first, second = inference(fixture), inference(fixture)
    evidence = candidate.payload["fixtureInference"]
    input_hash = deterministic_hash(fixture)
    first_hash, second_hash = deterministic_hash(first), deterministic_hash(second)
    return {
        "fixtureVersion": evidence["fixtureVersion"],
        "inputHash": input_hash,
        "outputHash": first_hash,
        "deterministic": first_hash == second_hash,
        "inputVerified": input_hash == evidence["inputHash"],
        "outputVerified": first_hash == evidence["expectedOutputHash"],
    }


def generate_acceptance_evidence_bundle(
    candidate: ReleaseManifest,
    validation: dict[str, Any],
    artifact_verification: dict[str, bool],
    fixture_reproduction: dict[str, Any],
) -> dict[str, Any]:
    payload = candidate.payload
    evidence_issues = sorted(
        [
            f"ARTIFACT_HASH_MISMATCH:{key}"
            for key, verified in artifact_verification.items()
            if not verified
        ]
        + (
            ["FIXTURE_REPRODUCTION_FAILED"]
            if fixture_reproduction
            and not all(
                fixture_reproduction.get(key) is True
                for key in ("deterministic", "inputVerified", "outputVerified")
            )
            else []
        )
    )
    effective = "REJECTED" if evidence_issues else validation["effectiveRecommendation"]
    unsigned = {
        "bundleVersion": EVIDENCE_BUNDLE_VERSION,
        "candidateOnly": True,
        "operatingMode": "OFFLINE_RESEARCH",
        "autoPromoted": False,
        "runtimeModeChanged": False,
        "deployed": False,
        "trainingEligible": False,
        "requiresTailorMadeApproval": True,
        "versions": {
            key: payload[key]
            for key in (
                "engineVersion",
                "modelVersion",
                "taxonomyVersion",
                "contractVersion",
            )
        },
        "source": {
            "sourceCommit": payload["sourceCommit"],
            "buildIdentifier": payload["buildIdentifier"],
            "releaseManifestHash": payload["manifestHash"],
        },
        "datasetEvidence": {
            "trainingDatasetLineage": payload["trainingDatasetLineage"],
            "evaluationDatasetVersions": payload["evaluationDatasetVersions"],
            "calibrationDatasetVersion": payload["calibrationDatasetVersion"],
        },
        "tailorMadeAcceptanceInput": {
            "approvedEngineVersion": payload["engineVersion"],
            "approvedTaxonomyVersion": payload["taxonomyVersion"],
            "evaluationDatasetVersions": payload["evaluationDatasetVersions"],
            "observedIndependentSampleCount": payload["performanceMetrics"][
                "independentSampleCount"
            ],
            "observedMeasurementCoverage": payload["performanceMetrics"][
                "measurementCoverage"
            ],
            "observedOverallMaeCm": payload["performanceMetrics"]["overallMaeCm"],
            "observedCriticalMeasurementMaeCm": payload["performanceMetrics"][
                "criticalMeasurementMaeCm"
            ],
            "confidenceCalibrated": payload["performanceMetrics"][
                "confidenceCalibrated"
            ],
            "observedFailureRates": payload["failureRates"],
            "observedAbstentionRates": payload["abstentionRates"],
            "observedLatencyMetrics": payload["latencyMetrics"],
        },
        "remainingGovernanceEvidence": [
            "APPROVED_ADAPTER_VERSION",
            "PRODUCT_APPROVED_THRESHOLDS",
            "BIAS_AND_PERCENTILE_ERROR_GATES",
            "PROVIDER_DISAGREEMENT",
            "MANUAL_EVIDENCE",
            "FIT_OUTCOME_AND_REMAKE_GUARDRAILS",
            "SECURITY_REVIEW",
            "PRIVACY_REVIEW",
            "RETENTION_DELETION",
            "CONSENT_TRAINING_RIGHTS",
            "ROLLBACK_REHEARSAL",
            "AUTHENTICATED_MOBILE_DESKTOP_QA",
            "OPERATIONAL_MONITORING",
            "ADMINISTRATOR_APPROVALS",
        ],
        "measurementScope": {
            "supported": payload["supportedMeasurementKeys"],
            "unsupported": payload["unsupportedMeasurementKeys"],
        },
        "inputRequirements": payload["approvedInputRequirements"],
        "knownLimitations": payload["knownLimitations"],
        "metrics": {
            "performance": payload["performanceMetrics"],
            "subgroups": payload["subgroupMetrics"],
            "failureRates": payload["failureRates"],
            "abstentionRates": payload["abstentionRates"],
            "latency": payload["latencyMetrics"],
        },
        "assurance": {
            "securityScanStatus": payload["securityScanStatus"],
            "dependencyScanStatus": payload["dependencyScanStatus"],
            "reproducibilityStatus": payload["reproducibilityStatus"],
            "artifactVerification": artifact_verification,
            "fixtureReproduction": fixture_reproduction,
            "rollbackArtifact": payload["rollbackArtifact"],
        },
        "recommendation": {
            "requested": validation["requestedRecommendation"],
            "effective": effective,
            "recommendationOnly": True,
        },
        "validation": {**validation, "packagingEvidenceIssues": evidence_issues},
        "approvalReferences": payload["approvalReferences"],
    }
    return {**unsigned, "bundleHash": deterministic_hash(unsigned)}


def write_bundle(bundle: dict[str, Any], destination: str | Path) -> None:
    Path(destination).write_text(
        json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n",
        encoding="utf-8",
    )
