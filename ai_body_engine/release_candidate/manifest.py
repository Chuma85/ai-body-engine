from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import re
from typing import Any

from ai_body_engine.contracts.body_engine_result_v1 import CANONICAL_MEASUREMENTS
from ai_body_engine.offline_evaluation.manifest import (
    deterministic_hash,
    reject_privacy_fields,
)


RELEASE_MANIFEST_VERSION = "body-engine-release-manifest/1.0.0"
EVIDENCE_BUNDLE_VERSION = "tailormade-body-engine-acceptance-evidence/1.0.0"
SHA256 = re.compile(r"sha256:[a-f0-9]{64}")
SAFE_REFERENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{2,255}")
SOURCE_COMMIT = re.compile(r"[a-f0-9]{7,64}")


class ReleaseManifestError(ValueError):
    pass


class ReleaseRecommendation(str, Enum):
    REJECTED = "REJECTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    SHADOW_ONLY = "SHADOW_ONLY"
    ASSISTED_REVIEW_CANDIDATE = "ASSISTED_REVIEW_CANDIDATE"
    HYBRID_CANDIDATE = "HYBRID_CANDIDATE"
    PRIMARY_CANDIDATE = "PRIMARY_CANDIDATE"


@dataclass(frozen=True)
class ReleaseManifest:
    payload: dict[str, Any]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ReleaseManifest":
        reject_privacy_fields(payload)
        required = {
            "manifestVersion",
            "engineVersion",
            "modelVersion",
            "taxonomyVersion",
            "contractVersion",
            "sourceCommit",
            "buildIdentifier",
            "modelArtifactHash",
            "dependencyLockHash",
            "inferenceConfigurationHash",
            "trainingDatasetLineage",
            "evaluationDatasetVersions",
            "calibrationDatasetVersion",
            "supportedMeasurementKeys",
            "unsupportedMeasurementKeys",
            "approvedInputRequirements",
            "knownLimitations",
            "performanceMetrics",
            "subgroupMetrics",
            "failureRates",
            "abstentionRates",
            "latencyMetrics",
            "securityScanStatus",
            "dependencyScanStatus",
            "reproducibilityStatus",
            "rollbackArtifact",
            "releaseRecommendation",
            "approvalReferences",
            "fixtureInference",
            "manifestHash",
        }
        if set(payload) != required:
            raise ReleaseManifestError("release manifest fields are invalid")
        if payload["manifestVersion"] != RELEASE_MANIFEST_VERSION:
            raise ReleaseManifestError("unsupported release manifest version")
        for field in (
            "engineVersion",
            "modelVersion",
            "taxonomyVersion",
            "contractVersion",
            "buildIdentifier",
        ):
            safe_reference(payload[field], field)
        if not SOURCE_COMMIT.fullmatch(str(payload["sourceCommit"])):
            raise ReleaseManifestError("sourceCommit must be a git commit hash")
        for field in (
            "modelArtifactHash",
            "dependencyLockHash",
            "inferenceConfigurationHash",
        ):
            valid_hash(payload[field], field)
        lineage = require_nonempty_list(
            payload["trainingDatasetLineage"], "trainingDatasetLineage"
        )
        for item in lineage:
            if not isinstance(item, dict) or set(item) != {
                "datasetVersion",
                "lineageHash",
                "authorizationClassification",
            }:
                raise ReleaseManifestError("training dataset lineage is invalid")
            safe_reference(item["datasetVersion"], "datasetVersion")
            valid_hash(item["lineageHash"], "lineageHash")
            safe_reference(
                item["authorizationClassification"], "authorizationClassification"
            )
        string_list(
            payload["evaluationDatasetVersions"],
            "evaluationDatasetVersions",
            required=True,
        )
        safe_reference(
            payload["calibrationDatasetVersion"], "calibrationDatasetVersion"
        )
        supported = canonical_keys(
            payload["supportedMeasurementKeys"], "supportedMeasurementKeys"
        )
        unsupported = canonical_keys(
            payload["unsupportedMeasurementKeys"], "unsupportedMeasurementKeys"
        )
        if supported & unsupported or supported | unsupported != set(
            CANONICAL_MEASUREMENTS
        ):
            raise ReleaseManifestError(
                "supported and unsupported measurement keys must partition the taxonomy"
            )
        string_list(
            payload["approvedInputRequirements"],
            "approvedInputRequirements",
            required=True,
        )
        string_list(payload["knownLimitations"], "knownLimitations", required=True)
        validate_metrics(payload["performanceMetrics"])
        validate_metric_map(payload["subgroupMetrics"], "subgroupMetrics")
        validate_rate_map(payload["failureRates"], "failureRates")
        validate_rate_map(payload["abstentionRates"], "abstentionRates")
        validate_latency(payload["latencyMetrics"])
        for field in (
            "securityScanStatus",
            "dependencyScanStatus",
            "reproducibilityStatus",
        ):
            if payload[field] not in {"PASS", "FAIL", "NOT_RUN"}:
                raise ReleaseManifestError(f"invalid {field}")
        rollback = payload["rollbackArtifact"]
        if not isinstance(rollback, dict) or set(rollback) != {
            "version",
            "artifactHash",
            "available",
        }:
            raise ReleaseManifestError("rollback artifact is invalid")
        safe_reference(rollback["version"], "rollback version")
        valid_hash(rollback["artifactHash"], "rollback artifact hash")
        if not isinstance(rollback["available"], bool):
            raise ReleaseManifestError("rollback availability must be boolean")
        try:
            ReleaseRecommendation(payload["releaseRecommendation"])
        except ValueError as error:
            raise ReleaseManifestError("invalid release recommendation") from error
        string_list(payload["approvalReferences"], "approvalReferences")
        fixture = payload["fixtureInference"]
        if not isinstance(fixture, dict) or set(fixture) != {
            "fixtureVersion",
            "inputHash",
            "expectedOutputHash",
        }:
            raise ReleaseManifestError("fixture inference evidence is invalid")
        safe_reference(fixture["fixtureVersion"], "fixtureVersion")
        valid_hash(fixture["inputHash"], "inputHash")
        valid_hash(fixture["expectedOutputHash"], "expectedOutputHash")
        valid_hash(payload["manifestHash"], "manifestHash")
        unsigned = json.loads(json.dumps(payload))
        unsigned.pop("manifestHash")
        if payload["manifestHash"] != deterministic_hash(unsigned):
            raise ReleaseManifestError("release manifest hash mismatch")
        return cls(json.loads(json.dumps(payload)))

    @classmethod
    def load(cls, path: str | Path) -> "ReleaseManifest":
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ReleaseManifestError("release manifest cannot be read") from error
        if not isinstance(value, dict):
            raise ReleaseManifestError("release manifest must be an object")
        return cls.from_dict(value)


def signed_manifest(payload: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(payload))
    result.pop("manifestHash", None)
    result["manifestHash"] = deterministic_hash(result)
    return result


def valid_hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ReleaseManifestError(f"{field} must be sha256")
    return value


def safe_reference(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SAFE_REFERENCE.fullmatch(value):
        raise ReleaseManifestError(f"{field} must be an opaque safe reference")
    return value


def require_nonempty_list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ReleaseManifestError(f"{field} must be a non-empty list")
    return value


def string_list(value: Any, field: str, required: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list) or (required and not value):
        raise ReleaseManifestError(f"{field} must be a list")
    return tuple(safe_reference(item, field) for item in value)


def canonical_keys(value: Any, field: str) -> set[str]:
    keys = set(string_list(value, field))
    if len(keys) != len(value) or not keys.issubset(CANONICAL_MEASUREMENTS):
        raise ReleaseManifestError(f"{field} contains invalid canonical keys")
    return keys


def validate_metrics(value: Any) -> None:
    required = {
        "independentSampleCount",
        "measurementCoverage",
        "overallMaeCm",
        "criticalMeasurementMaeCm",
        "confidenceCalibrated",
        "confidenceCalibrationError",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ReleaseManifestError("performance metrics are invalid")
    if (
        not isinstance(value["independentSampleCount"], int)
        or value["independentSampleCount"] < 0
    ):
        raise ReleaseManifestError("independent sample count is invalid")
    if not isinstance(value["confidenceCalibrated"], bool):
        raise ReleaseManifestError("confidence calibration status is invalid")
    validate_ratio(value["measurementCoverage"], "measurementCoverage")
    validate_number(value["overallMaeCm"], "overallMaeCm")
    validate_number(value["confidenceCalibrationError"], "confidenceCalibrationError")
    validate_metric_map(value["criticalMeasurementMaeCm"], "criticalMeasurementMaeCm")


def validate_metric_map(value: Any, field: str) -> None:
    if not isinstance(value, dict):
        raise ReleaseManifestError(f"{field} must be an object")
    for key, metric in value.items():
        safe_reference(key, field)
        validate_number(metric, field)


def validate_rate_map(value: Any, field: str) -> None:
    if not isinstance(value, dict) or not value:
        raise ReleaseManifestError(f"{field} must be a non-empty object")
    for key, rate in value.items():
        safe_reference(key, field)
        validate_ratio(rate, field)


def validate_latency(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {"p50Ms", "p95Ms", "p99Ms"}:
        raise ReleaseManifestError("latency metrics are invalid")
    for field, metric in value.items():
        validate_number(metric, field)
    if not value["p50Ms"] <= value["p95Ms"] <= value["p99Ms"]:
        raise ReleaseManifestError("latency percentiles are not ordered")


def validate_number(value: Any, field: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ReleaseManifestError(f"{field} must be a non-negative finite number")


def validate_ratio(value: Any, field: str) -> None:
    validate_number(value, field)
    if value > 1:
        raise ReleaseManifestError(f"{field} must be between zero and one")
