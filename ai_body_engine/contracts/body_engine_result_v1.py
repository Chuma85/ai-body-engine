from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import re
from typing import Any, Protocol


CONTRACT_VERSION = "body-engine-result/1.0.0"
ENGINE_VERSION = "abe-contract-alignment/1.0.0"


class ContractValidationError(ValueError):
    pass


class OperatingMode(str, Enum):
    OFFLINE_RESEARCH = "OFFLINE_RESEARCH"
    SHADOW = "SHADOW"
    ASSISTED_REVIEW = "ASSISTED_REVIEW"
    HYBRID = "HYBRID"
    PRIMARY = "PRIMARY"
    FALLBACK = "FALLBACK"


class DatasetClassification(str, Enum):
    SYNTHETIC_RESEARCH = "SYNTHETIC_RESEARCH"
    INTERNAL_QA = "INTERNAL_QA"
    SANDBOX = "SANDBOX"
    EVALUATION_ONLY = "EVALUATION_ONLY"
    APPROVED_PRODUCTION_TRAINING = "APPROVED_PRODUCTION_TRAINING"
    PRODUCTION_INFERENCE_NOT_TRAINING_AUTHORIZED = (
        "PRODUCTION_INFERENCE_NOT_TRAINING_AUTHORIZED"
    )


class MeasurementStatus(str, Enum):
    DIRECT = "DIRECT"
    DERIVED = "DERIVED"


class ValidationStatus(str, Enum):
    VALID = "VALID"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class Provenance:
    sourceType: str
    sourceReference: str
    providerIndependent: bool
    generatedAt: str
    version: str
    originalKey: str | None = None
    originalUnit: str | None = None


@dataclass(frozen=True)
class Confidence:
    score: float
    level: str
    basis: tuple[str, ...]
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ContractValidationError("confidence score must be between 0 and 1")
        expected = (
            "HIGH" if self.score >= 0.85 else "MEDIUM" if self.score >= 0.6 else "LOW"
        )
        if self.level != expected or not self.basis:
            raise ContractValidationError(
                "confidence level must match score and include a basis"
            )


@dataclass(frozen=True)
class UncertaintyRange:
    low: float
    high: float
    unit: str = "CM"

    def __post_init__(self) -> None:
        if (
            not all(math.isfinite(v) for v in (self.low, self.high))
            or self.low > self.high
        ):
            raise ContractValidationError("invalid uncertainty range")


@dataclass(frozen=True)
class Measurement:
    canonicalKey: str
    displayName: str
    value: float
    unit: str
    status: MeasurementStatus
    confidence: Confidence
    confidenceBasis: tuple[str, ...]
    bodyRegion: str
    provenance: tuple[Provenance, ...]
    modelVersion: str
    qualityWarnings: tuple[str, ...]
    validationStatus: ValidationStatus
    uncertaintyRange: UncertaintyRange | None = None

    def __post_init__(self) -> None:
        definition = CANONICAL_MEASUREMENTS.get(self.canonicalKey)
        if definition is None:
            raise ContractValidationError(f"unknown canonical key: {self.canonicalKey}")
        if self.unit != definition[2] or self.bodyRegion != definition[1]:
            raise ContractValidationError(
                f"canonical metadata mismatch for {self.canonicalKey}"
            )
        if (
            not math.isfinite(self.value)
            or not self.provenance
            or not self.confidenceBasis
        ):
            raise ContractValidationError(
                "measurement requires finite value, provenance, and confidence basis"
            )


@dataclass(frozen=True)
class MannequinOutput:
    boundaryVersion: str
    normalizedMeasurements: tuple[dict[str, Any], ...]
    normalizedGeometryReference: str | None = None
    rendererHint: str | None = None


@dataclass(frozen=True)
class ComparisonEvidence:
    canonicalKey: str
    bodyEngineEstimate: float | None = None
    providerEstimate: float | None = None
    manualMeasurement: float | None = None
    acceptedCanonicalMeasurement: float | None = None
    finalFitEvidence: str | None = None


@dataclass(frozen=True)
class BodyEngineResultV1:
    contractVersion: str
    engineVersion: str
    modelVersion: str
    runId: str
    inputReference: str
    operatingMode: OperatingMode
    startedAt: str
    completedAt: str
    processingDurationMs: int
    measurements: tuple[Measurement, ...]
    overallConfidence: Confidence
    qualityWarnings: tuple[str, ...]
    failureCategory: str | None
    datasetClassification: DatasetClassification
    trainingEligible: bool
    provenance: tuple[Provenance, ...]
    mannequin: MannequinOutput | None = None
    comparisonEvidence: tuple[ComparisonEvidence, ...] = ()
    requestId: str = ""
    executionId: str = ""
    taxonomyVersion: str = "canonical-measurement/1.0.0"
    status: str = "SUCCESS"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    inputEvidenceSummary: dict[str, Any] = field(default_factory=dict)
    failure: dict[str, Any] | None = None
    canonicalEffect: bool = False
    customerVisible: bool = False

    def __post_init__(self) -> None:
        if self.contractVersion != CONTRACT_VERSION:
            raise ContractValidationError(
                f"unsupported contract version: {self.contractVersion}"
            )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{2,127}", self.inputReference):
            raise ContractValidationError(
                "inputReference must be an opaque safe internal reference"
            )
        if self.processingDurationMs < 0 or not self.provenance:
            raise ContractValidationError("invalid duration or missing provenance")
        if (
            self.trainingEligible
            and self.datasetClassification
            is not DatasetClassification.APPROVED_PRODUCTION_TRAINING
        ):
            raise ContractValidationError(
                "training eligibility requires approved production training classification"
            )
        if (
            self.operatingMode in {OperatingMode.OFFLINE_RESEARCH, OperatingMode.SHADOW}
            and self.trainingEligible
        ):
            raise ContractValidationError(
                f"{self.operatingMode.value} output cannot authorize training"
            )
        if self.operatingMode is OperatingMode.SHADOW and (
            self.canonicalEffect or self.customerVisible or self.trainingEligible
        ):
            raise ContractValidationError("SHADOW output must remain comparison-only")
        assert_safe_metadata(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        payload = _enum_values(asdict(self))
        # Stable boundary names while preserving the original Python API.
        payload["globalConfidence"] = payload["overallConfidence"]
        payload["warnings"] = payload["qualityWarnings"]
        return payload

    def to_json(self) -> str:
        return (
            json.dumps(
                self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
            )
            + "\n"
        )


# display name, region, unit. Mirrors TailorMade measurement-taxonomy.ts.
CANONICAL_MEASUREMENTS: dict[str, tuple[str, str, str]] = {
    "HEIGHT": ("Height", "FULL_BODY", "CM"),
    "WEIGHT": ("Weight", "FULL_BODY", "KG"),
    "SHOULDER_WIDTH": ("Shoulder width", "SHOULDER_BACK", "CM"),
    "SHOULDER_LENGTH": ("Shoulder length", "SHOULDER_BACK", "CM"),
    "CHEST": ("Chest circumference", "TORSO", "CM"),
    "BUST": ("Bust circumference", "TORSO", "CM"),
    "WAIST": ("Waist circumference", "WAIST_HIP", "CM"),
    "ABDOMEN": ("Abdomen circumference", "WAIST_HIP", "CM"),
    "HIP": ("Hip circumference", "WAIST_HIP", "CM"),
    "NECK": ("Neck circumference", "HEAD_NECK", "CM"),
    "SLEEVE_LENGTH": ("Sleeve length", "ARM", "CM"),
    "ARM_LENGTH": ("Arm length", "ARM", "CM"),
    "BICEP": ("Upper-arm circumference", "ARM", "CM"),
    "WRIST": ("Wrist circumference", "ARM", "CM"),
    "TORSO_LENGTH": ("Torso length", "TORSO", "CM"),
    "INSEAM": ("Inseam", "LEG", "CM"),
    "OUTSEAM": ("Outseam", "LEG", "CM"),
    "THIGH": ("Thigh circumference", "LEG", "CM"),
    "KNEE": ("Knee circumference", "LEG", "CM"),
    "CALF": ("Calf circumference", "LEG", "CM"),
    "ANKLE": ("Ankle circumference", "LEG", "CM"),
    "TOP_LENGTH": ("Top length", "GARMENT_LENGTH", "CM"),
    "TROUSER_LENGTH": ("Trouser length", "GARMENT_LENGTH", "CM"),
}

ALIASES = {
    "height_cm": "HEIGHT",
    "weight_kg": "WEIGHT",
    "shoulder_width_cm": "SHOULDER_WIDTH",
    "chest_cm": "CHEST",
    "waist_cm": "WAIST",
    "abdomen_cm": "ABDOMEN",
    "hip_cm": "HIP",
    "neck_cm": "NECK",
    "sleeve_shoulder_to_wrist_cm": "SLEEVE_LENGTH",
    "bicep_cm": "BICEP",
    "wrist_cm": "WRIST",
    "inseam_cm": "INSEAM",
    "outseam_cm": "OUTSEAM",
    "thigh_cm": "THIGH",
    "knee_cm": "KNEE",
    "calf_cm": "CALF",
    "ankle_cm": "ANKLE",
    "bust_cm": "BUST",
}
AMBIGUOUS_KEYS = {
    "shoulder",
    "shoulder_cm",
    "across_shoulder",
    "across_back",
    "across_back_cm",
    "sleeve",
    "sleeve_cm",
    "arm",
    "arm_cm",
    "stomach",
    "stomach_cm",
    "trouser_length_cm",
}
DEPRECATED_KEYS = {
    "chest_circumference": "CHEST",
    "bust_circumference": "BUST",
    "upper_arm_circumference": "BICEP",
    "wrist_circumference": "WRIST",
}


def resolve_measurement_key(source_key: str) -> str:
    token = source_key.strip().lower().replace("-", "_").replace(" ", "_")
    if token in AMBIGUOUS_KEYS:
        raise ContractValidationError(f"ambiguous measurement key: {source_key}")
    if token.upper() in CANONICAL_MEASUREMENTS:
        return token.upper()
    if token in DEPRECATED_KEYS:
        return DEPRECATED_KEYS[token]
    if token not in ALIASES:
        raise ContractValidationError(f"unknown measurement key: {source_key}")
    return ALIASES[token]


def normalize_value(value: float, source_unit: str, canonical_key: str) -> float:
    unit = source_unit.strip().upper()
    expected = CANONICAL_MEASUREMENTS[canonical_key][2]
    conversions = {
        ("MM", "CM"): 0.1,
        ("M", "CM"): 100.0,
        ("IN", "CM"): 2.54,
        ("LB", "KG"): 0.45359237,
    }
    if unit == expected:
        result = float(value)
    elif (unit, expected) in conversions:
        result = float(value) * conversions[(unit, expected)]
    else:
        raise ContractValidationError(
            f"incompatible unit {source_unit} for {canonical_key}"
        )
    if not math.isfinite(result):
        raise ContractValidationError("measurement value must be finite")
    return round(result, 4)


def training_eligible(
    classification: DatasetClassification, manifest: dict[str, Any] | None = None
) -> bool:
    if (
        classification is not DatasetClassification.APPROVED_PRODUCTION_TRAINING
        or not manifest
    ):
        return False
    return (
        manifest.get("classification") == classification.value
        and manifest.get("trainingEligible") is True
        and bool(manifest.get("approvedBy"))
        and bool(manifest.get("approvedAt"))
    )


PROHIBITED_KEYS = re.compile(
    r"(raw.*image|image.*bytes|credential|password|secret|token|api.?key|local.?path|debug)",
    re.I,
)
PATH_VALUE = re.compile(r"(^[A-Za-z]:[\\/]|^/home/|^/Users/|^file://|\\\\)")


def assert_safe_metadata(value: Any, key: str = "root") -> None:
    if PROHIBITED_KEYS.search(key):
        raise ContractValidationError(f"unsafe metadata key: {key}")
    if isinstance(value, dict):
        for child_key, child in value.items():
            assert_safe_metadata(child, str(child_key))
    elif isinstance(value, (list, tuple)):
        for child in value:
            assert_safe_metadata(child, key)
    elif isinstance(value, str) and PATH_VALUE.search(value):
        raise ContractValidationError(f"unsafe path-like metadata value in {key}")


def _enum_values(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _enum_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_enum_values(item) for item in value]
    return value


class FutureSecureServiceAdapter(Protocol):
    """Boundary only: intentionally no network implementation in ABE-1."""

    def submit(self, result: BodyEngineResultV1) -> str: ...


class JsonResultAdapter:
    def write(self, result: BodyEngineResultV1, destination: str | Path) -> None:
        Path(destination).write_text(result.to_json(), encoding="utf-8")


class LocalEvaluationAdapter:
    def record(self, result: BodyEngineResultV1) -> dict[str, Any]:
        return {
            "runId": result.runId,
            "measurementCount": len(result.measurements),
            "overallConfidence": result.overallConfidence.score,
            "trainingEligible": False,
        }
