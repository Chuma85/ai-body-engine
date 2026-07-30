from __future__ import annotations

from dataclasses import replace

from ai_body_engine.contracts.body_engine_result_v1 import (
    CONTRACT_VERSION,
    BodyEngineResultV1,
    Confidence,
    DatasetClassification,
    Measurement,
    MeasurementStatus,
    OperatingMode,
    Provenance,
    ValidationStatus,
)

from .evidence import (
    EVIDENCE_SCHEMA_VERSION,
    EvidenceTiming,
    NormalizedMeasurementEvidence,
    NormalizedScanEvidence,
)


FIXTURE_TIMESTAMP = "2026-01-01T00:00:02Z"


def synthetic_provenance(source: str = "SYNTHETIC_FIXTURE") -> Provenance:
    return Provenance(source, "fixture:abe2-001", True, "2026-01-01T00:00:00Z", "1")


def synthetic_engine_result() -> BodyEngineResultV1:
    provenance = synthetic_provenance("BODY_ENGINE_RESEARCH")
    confidence = Confidence(0.8, "MEDIUM", ("synthetic fixture",))
    measurements = (
        Measurement(
            "CHEST",
            "Chest circumference",
            100.0,
            "CM",
            MeasurementStatus.DERIVED,
            confidence,
            ("synthetic estimate",),
            "TORSO",
            (provenance,),
            "synthetic-model-1",
            (),
            ValidationStatus.VALID,
        ),
        Measurement(
            "WAIST",
            "Waist circumference",
            82.0,
            "CM",
            MeasurementStatus.DERIVED,
            confidence,
            ("synthetic estimate",),
            "WAIST_HIP",
            (provenance,),
            "synthetic-model-1",
            (),
            ValidationStatus.VALID,
        ),
    )
    return BodyEngineResultV1(
        CONTRACT_VERSION,
        "abe-contract-alignment/1.0.0",
        "synthetic-model-1",
        "run:abe2-001",
        "capture:abe2-001",
        OperatingMode.OFFLINE_RESEARCH,
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:01Z",
        1000,
        measurements,
        confidence,
        ("SYNTHETIC_ONLY",),
        None,
        DatasetClassification.SYNTHETIC_RESEARCH,
        False,
        (provenance,),
    )


def measurement(
    key: str, value: float | None, unit: str = "CM", confidence: float | None = 0.85
) -> NormalizedMeasurementEvidence:
    return NormalizedMeasurementEvidence(
        key, value, unit, confidence, (synthetic_provenance(),)
    )


def evidence(
    *measurements: NormalizedMeasurementEvidence, reference: str = "evidence:abe2-001"
) -> NormalizedScanEvidence:
    return NormalizedScanEvidence(
        EVIDENCE_SCHEMA_VERSION,
        reference,
        tuple(measurements),
        (synthetic_provenance(),),
        EvidenceTiming("2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z", 1000),
        DatasetClassification.SYNTHETIC_RESEARCH,
        {
            "boundaryVersion": "mannequin-output/1.0.0",
            "geometryReference": "geometry:synthetic-001",
        },
    )


def fixture_cases() -> dict[str, NormalizedScanEvidence]:
    return {
        "perfect_match": evidence(
            measurement("chest_cm", 100), measurement("waist_cm", 82)
        ),
        "small_deviation": evidence(
            measurement("CHEST", 100.5), measurement("WAIST", 81.5)
        ),
        "large_deviation": evidence(
            measurement("CHEST", 108), measurement("WAIST", 72)
        ),
        "missing_measurements": evidence(measurement("CHEST", 100)),
        "ambiguous_aliases": evidence(measurement("shoulder_cm", 44)),
        "unknown_names": evidence(measurement("provider_magic_girth", 90)),
        "unit_conversion": evidence(
            measurement("chest_cm", 39.37007874, "IN"),
            measurement("waist_cm", 820, "MM"),
        ),
        "empty_measurement_set": evidence(),
    }


def with_engine_measurements(
    result: BodyEngineResultV1, measurements: tuple[Measurement, ...]
) -> BodyEngineResultV1:
    return replace(result, measurements=measurements)
