from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from ai_body_engine.contracts.body_engine_result_v1 import (
    CONTRACT_VERSION,
    BodyEngineResultV1,
    AbstainReason,
    AbstainStatus,
    CalibratedConfidence,
    CalibrationLimitation,
    CalibrationMetadata,
    CalibrationMethod,
    ComparisonEvidence,
    Confidence,
    ContractValidationError,
    DatasetClassification,
    DerivationMethod,
    EvidenceSufficiency,
    ExplanationCode,
    JsonResultAdapter,
    LocalEvaluationAdapter,
    MannequinOutput,
    Measurement,
    MeasurementDecisionSupport,
    MeasurementStatus,
    ModelTaxonomyProvenance,
    OperatingMode,
    Provenance,
    RecommendationCategory,
    ReviewPriority,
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


def decision_support(
    *,
    score=0.8,
    calibrated=False,
    reason=None,
    model="research-model-1",
    taxonomy="canonical-measurement/1.0.0"
):
    abstained = reason is not None
    return MeasurementDecisionSupport(
        CalibratedConfidence(
            score,
            "HIGH" if score >= 0.85 else "MEDIUM" if score >= 0.6 else "LOW",
            calibrated,
            "calibration-metadata/1.0.0" if calibrated else None,
        ),
        (
            EvidenceSufficiency.INSUFFICIENT
            if abstained
            else EvidenceSufficiency.SUFFICIENT
        ),
        (
            DerivationMethod.NOT_APPLICABLE
            if abstained
            else DerivationMethod.GEOMETRIC_DERIVATION
        ),
        (),
        ReviewPriority.REQUIRED if abstained else ReviewPriority.ROUTINE,
        (
            (ExplanationCode.ABSTAINED, ExplanationCode.HUMAN_REVIEW_REQUIRED)
            if abstained
            else (
                ExplanationCode.DERIVED_FROM_GEOMETRY,
                ExplanationCode.HUMAN_REVIEW_REQUIRED,
            )
        ),
        (
            RecommendationCategory.NO_RECOMMENDATION
            if abstained
            else RecommendationCategory.REVIEW_ESTIMATE
        ),
        AbstainStatus.ABSTAINED if abstained else AbstainStatus.NOT_ABSTAINED,
        reason,
        ModelTaxonomyProvenance(model, taxonomy),
        None,
    )


def with_support(result, support):
    measurement = replace(
        result.measurements[0], uncertaintyRange=None, decisionSupport=support
    )
    return replace(result, measurements=(measurement,))


def calibration(model="research-model-1", keys=("CHEST",)):
    return CalibrationMetadata(
        "calibration-metadata/1.0.0",
        "approved-eval-2026-01",
        True,
        CalibrationMethod.ISOTONIC_REGRESSION,
        "2026-01-15",
        model,
        keys,
        (CalibrationLimitation.SYNTHETIC_ONLY,),
    )


def test_structured_explanations_and_safe_serialization_have_no_free_form_claims():
    result = with_support(sample_result(), decision_support())
    payload = json.loads(result.to_json())
    support = payload["measurements"][0]["decisionSupport"]
    assert support["explanationCodes"] == [
        "DERIVED_FROM_GEOMETRY",
        "HUMAN_REVIEW_REQUIRED",
    ]
    assert support["recommendationCategory"] == "REVIEW_ESTIMATE"
    assert "explanation" not in support and "recommendation" not in support
    assert payload["requiresHumanDecision"] is True


@pytest.mark.parametrize("reason", list(AbstainReason))
def test_all_explicit_abstention_reasons_are_bounded(reason):
    result = with_support(sample_result(), decision_support(reason=reason))
    support = result.measurements[0].decisionSupport
    assert support.abstainStatus is AbstainStatus.ABSTAINED
    assert support.abstainReason is reason
    assert support.recommendationCategory is RecommendationCategory.NO_RECOMMENDATION


def test_unsupported_measurement_abstains_without_a_recommendation():
    support = decision_support(reason=AbstainReason.UNSUPPORTED_MEASUREMENT)
    assert support.derivationMethod is DerivationMethod.NOT_APPLICABLE
    assert support.evidenceSufficiency is EvidenceSufficiency.INSUFFICIENT


def test_false_calibration_claim_is_prevented():
    with pytest.raises(ContractValidationError, match="no matching metadata"):
        with_support(sample_result(), decision_support(calibrated=True))
    with pytest.raises(ContractValidationError, match="approved evaluation set"):
        replace(calibration(), approvedEvaluationSet=False)


def test_low_confidence_output_can_explicitly_abstain():
    support = decision_support(score=0.3, reason=AbstainReason.LOW_CONFIDENCE)
    assert support.calibratedConfidence.level == "LOW"
    assert support.abstainStatus is AbstainStatus.ABSTAINED


def test_calibration_model_version_mismatch_fails_closed():
    base = sample_result()
    measurement = replace(
        base.measurements[0],
        uncertaintyRange=None,
        decisionSupport=decision_support(calibrated=True),
    )
    with pytest.raises(ContractValidationError, match="does not apply"):
        replace(
            base,
            measurements=(measurement,),
            calibrationMetadata=(calibration(model="other-model"),),
        )


def test_measured_calibration_is_serialized_with_versioned_scope():
    base = sample_result()
    measurement = replace(
        base.measurements[0],
        uncertaintyRange=None,
        decisionSupport=decision_support(calibrated=True),
    )
    result = replace(
        base, measurements=(measurement,), calibrationMetadata=(calibration(),)
    )
    payload = json.loads(result.to_json())
    assert (
        payload["measurements"][0]["decisionSupport"]["calibratedConfidence"][
            "calibrated"
        ]
        is True
    )
    assert payload["calibrationMetadata"][0]["applicableMeasurementKeys"] == ["CHEST"]


def test_taxonomy_mismatch_fails_closed_and_can_be_an_abstention_reason():
    with pytest.raises(ContractValidationError, match="taxonomy provenance mismatch"):
        with_support(
            sample_result(), decision_support(taxonomy="canonical-measurement/2.0.0")
        )
    support = decision_support(reason=AbstainReason.TAXONOMY_MISMATCH)
    assert support.abstainReason is AbstainReason.TAXONOMY_MISMATCH


def test_assisted_review_has_no_canonical_authority():
    result = replace(
        with_support(sample_result(), decision_support()),
        operatingMode=OperatingMode.ASSISTED_REVIEW,
    )
    assert (
        result.canonicalEffect
        is result.customerVisible
        is result.trainingEligible
        is False
    )
    assert result.requiresHumanDecision is True
    with pytest.raises(ContractValidationError, match="ASSISTED_REVIEW"):
        replace(result, canonicalEffect=True)
    with pytest.raises(ContractValidationError, match="ASSISTED_REVIEW"):
        replace(result, requiresHumanDecision=False)
