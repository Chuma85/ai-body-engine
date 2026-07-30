from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from ai_body_engine.contracts.body_engine_result_v1 import (
    CONTRACT_VERSION,
    BodyEngineResultV1,
    ComparisonEvidence,
    Confidence,
    ContractValidationError,
    DatasetClassification,
    JsonResultAdapter,
    LocalEvaluationAdapter,
    MannequinOutput,
    Measurement,
    MeasurementStatus,
    OperatingMode,
    Provenance,
    UncertaintyRange,
    ValidationStatus,
    assert_safe_metadata,
    normalize_value,
    resolve_measurement_key,
    training_eligible,
)


def sample_result() -> BodyEngineResultV1:
    provenance = Provenance(
        "BODY_ENGINE_RESEARCH",
        "dataset:synthetic-001",
        True,
        "2026-01-01T00:00:01Z",
        "1",
        "chest_cm",
        "IN",
    )
    confidence = Confidence(
        0.8, "MEDIUM", ("synthetic calibration",), ("not real-world validated",)
    )
    measurement = Measurement(
        "CHEST",
        "Chest circumference",
        101.6,
        "CM",
        MeasurementStatus.DERIVED,
        confidence,
        ("geometry plus residual",),
        "TORSO",
        (provenance,),
        "research-model-1",
        ("SYNTHETIC_ONLY",),
        ValidationStatus.NEEDS_REVIEW,
        UncertaintyRange(98.0, 105.0),
    )
    return BodyEngineResultV1(
        CONTRACT_VERSION,
        "abe-test/1",
        "research-model-1",
        "run:test-001",
        "capture:test-001",
        OperatingMode.OFFLINE_RESEARCH,
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:01Z",
        1000,
        (measurement,),
        confidence,
        ("NOT_PRODUCTION_READY",),
        None,
        DatasetClassification.SYNTHETIC_RESEARCH,
        False,
        (provenance,),
        MannequinOutput(
            "mannequin-output/1.0.0",
            ({"canonicalKey": "CHEST", "value": 101.6, "unit": "CM"},),
            "geometry:test-001",
            "MAKEHUMAN_REPLACEABLE",
        ),
        (ComparisonEvidence("CHEST", bodyEngineEstimate=101.6),),
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("chest_cm", "CHEST"),
        ("CHEST", "CHEST"),
        ("chest_circumference", "CHEST"),
        ("sleeve_shoulder_to_wrist_cm", "SLEEVE_LENGTH"),
    ],
)
def test_mapping_and_aliases(source, expected):
    assert resolve_measurement_key(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "shoulder_cm",
        "across_back_cm",
        "sleeve_cm",
        "arm_lengthish",
        "provider_person_id",
    ],
)
def test_ambiguous_and_unknown_keys_fail_closed(source):
    with pytest.raises(ContractValidationError):
        resolve_measurement_key(source)


def test_unit_normalization_and_incompatible_units():
    assert normalize_value(40, "IN", "CHEST") == 101.6
    assert normalize_value(1000, "MM", "CHEST") == 100
    assert normalize_value(150, "LB", "WEIGHT") == 68.0389
    with pytest.raises(ContractValidationError):
        normalize_value(1, "KG", "CHEST")


def test_contract_has_confidence_status_provenance_and_deterministic_serialization():
    result = sample_result()
    assert result.measurements[0].status is MeasurementStatus.DERIVED
    assert result.measurements[0].confidence.basis
    assert result.to_json() == result.to_json()
    assert json.loads(result.to_json())["contractVersion"] == CONTRACT_VERSION
    with patch("pathlib.Path.write_text") as write_text:
        JsonResultAdapter().write(result, "opaque-result.json")
        write_text.assert_called_once_with(result.to_json(), encoding="utf-8")
    assert LocalEvaluationAdapter().record(result)["trainingEligible"] is False


def test_direct_and_derived_status_remain_distinct():
    derived = sample_result().measurements[0]
    direct = replace(derived, status=MeasurementStatus.DIRECT)
    assert derived.status is MeasurementStatus.DERIVED
    assert direct.status is MeasurementStatus.DIRECT


def test_training_defaults_closed_and_requires_approved_manifest():
    approved = {
        "classification": "APPROVED_PRODUCTION_TRAINING",
        "trainingEligible": True,
        "approvedBy": "review-board",
        "approvedAt": "2026-01-01T00:00:00Z",
    }
    assert (
        training_eligible(DatasetClassification.SYNTHETIC_RESEARCH, approved) is False
    )
    assert (
        training_eligible(DatasetClassification.APPROVED_PRODUCTION_TRAINING) is False
    )
    assert (
        training_eligible(DatasetClassification.APPROVED_PRODUCTION_TRAINING, approved)
        is True
    )
    with pytest.raises(ContractValidationError):
        replace(sample_result(), trainingEligible=True)


@pytest.mark.parametrize(
    "metadata",
    [
        {"rawImageBytes": "abc"},
        {"credentials": "x"},
        {"note": "C:\\private\\capture.jpg"},
        {"local_path": "/home/user/a.jpg"},
    ],
)
def test_unsafe_metadata_is_rejected(metadata):
    with pytest.raises(ContractValidationError):
        assert_safe_metadata(metadata)


def test_mannequin_boundary_is_canonical_and_replaceable():
    mannequin = sample_result().mannequin
    assert mannequin and mannequin.boundaryVersion == "mannequin-output/1.0.0"
    assert mannequin.normalizedMeasurements[0]["canonicalKey"] == "CHEST"
    assert "makehuman" not in mannequin.normalizedMeasurements[0]


def test_contract_version_fails_closed():
    with pytest.raises(ContractValidationError):
        replace(sample_result(), contractVersion="body-engine-result/2.0.0")
