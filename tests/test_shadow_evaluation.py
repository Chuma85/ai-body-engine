from dataclasses import replace
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from ai_body_engine.contracts.body_engine_result_v1 import (
    DatasetClassification,
    OperatingMode,
)
from ai_body_engine.shadow.comparator import ComparisonStatus
from ai_body_engine.shadow.evaluator import COMPARISON_VERSION, ShadowEvaluator
from ai_body_engine.shadow.fixtures import (
    FIXTURE_TIMESTAMP,
    fixture_cases,
    measurement,
    synthetic_engine_result,
)
from ai_body_engine.shadow.serializer import serialize


def evaluate(case: str):
    return ShadowEvaluator().evaluate(
        fixture_cases()[case], synthetic_engine_result(), FIXTURE_TIMESTAMP
    )


def statuses(case: str) -> set[ComparisonStatus]:
    return {item.comparisonStatus for item in evaluate(case).comparisons}


def test_canonical_mapping_and_perfect_comparison():
    result = evaluate("perfect_match")
    assert statuses("perfect_match") == {ComparisonStatus.MATCH}
    assert [item.canonicalKey for item in result.comparisons] == ["CHEST", "WAIST"]
    assert all(item.absoluteDifference == 0 for item in result.comparisons)
    assert all(
        item.providerConfidence == 0.85 and item.engineConfidence == 0.8
        for item in result.comparisons
    )


def test_small_and_large_deviations():
    assert statuses("small_deviation") == {ComparisonStatus.WITHIN_TOLERANCE}
    assert statuses("large_deviation") == {ComparisonStatus.OUTSIDE_TOLERANCE}
    chest = next(
        item
        for item in evaluate("large_deviation").comparisons
        if item.canonicalKey == "CHEST"
    )
    assert chest.absoluteDifference == 8
    assert chest.percentageDifference == 7.4074


def test_missing_provider_and_empty_measurement_set():
    assert ComparisonStatus.MISSING_PROVIDER in statuses("missing_measurements")
    empty = evaluate("empty_measurement_set")
    assert statuses("empty_measurement_set") == {ComparisonStatus.MISSING_PROVIDER}
    assert empty.missingMeasurements == ("CHEST", "WAIST")


def test_missing_engine_value():
    evidence = fixture_cases()["perfect_match"]
    engine = replace(
        synthetic_engine_result(),
        measurements=synthetic_engine_result().measurements[:1],
    )
    result = ShadowEvaluator().evaluate(evidence, engine, FIXTURE_TIMESTAMP)
    assert ComparisonStatus.MISSING_ENGINE in {
        item.comparisonStatus for item in result.comparisons
    }


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("ambiguous_aliases", ComparisonStatus.AMBIGUOUS),
        ("unknown_names", ComparisonStatus.UNKNOWN),
    ],
)
def test_unknown_and_ambiguous_mappings_fail_closed(case, expected):
    result = evaluate(case)
    rejected = next(
        item for item in result.comparisons if item.comparisonStatus is expected
    )
    assert rejected.providerValue is None
    assert rejected.engineValue is None
    assert rejected.mappingStatus == "REJECTED"
    assert result.taxonomyWarnings


def test_incompatible_unit_is_unmapped():
    evidence = replace(
        fixture_cases()["perfect_match"],
        measurements=(measurement("chest_cm", 100, "KG"),),
    )
    result = ShadowEvaluator().evaluate(
        evidence, synthetic_engine_result(), FIXTURE_TIMESTAMP
    )
    assert ComparisonStatus.UNMAPPED in {
        item.comparisonStatus for item in result.comparisons
    }


def test_duplicate_aliases_are_unmapped_and_never_compared():
    evidence = replace(
        fixture_cases()["perfect_match"],
        measurements=(measurement("CHEST", 100), measurement("chest_cm", 100)),
    )
    result = ShadowEvaluator().evaluate(
        evidence, synthetic_engine_result(), FIXTURE_TIMESTAMP
    )
    chest = [item for item in result.comparisons if item.canonicalKey == "CHEST"]
    assert chest
    assert all(item.comparisonStatus is ComparisonStatus.UNMAPPED for item in chest)
    assert all(
        item.providerValue is None and item.engineValue is None for item in chest
    )


def test_unit_normalization():
    result = evaluate("unit_conversion")
    assert statuses("unit_conversion") == {ComparisonStatus.MATCH}
    assert [item.providerValue for item in result.comparisons] == [100.0, 82.0]
    assert all(item.normalizedUnit == "CM" for item in result.comparisons)


def test_serialization_hash_and_output_are_deterministic():
    first = evaluate("small_deviation")
    second = evaluate("small_deviation")
    assert serialize(first) == serialize(second)
    assert first.comparisonFingerprint == second.comparisonFingerprint
    assert (
        first.evidenceManifest.deterministicHash
        == second.evidenceManifest.deterministicHash
    )
    assert first.comparisonFingerprint.startswith("sha256:")


def test_schema_validation():
    schema = json.loads(
        Path("schemas/shadow-comparison-result-v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(evaluate("perfect_match").to_dict())


def test_manifest_versions_provenance_and_zero_customer_impact():
    result = evaluate("perfect_match")
    assert result.evaluationVersion == COMPARISON_VERSION
    assert result.operatingMode == "OFFLINE_RESEARCH"
    assert result.customerImpact is False
    assert result.evidenceManifest.datasetClassification == "SYNTHETIC_RESEARCH"
    assert result.evidenceManifest.provenance
    assert result.evidenceManifest.measurementManifest


def test_non_offline_or_non_synthetic_evaluation_is_rejected():
    evaluator = ShadowEvaluator()
    with pytest.raises(ValueError, match="OFFLINE_RESEARCH"):
        evaluator.evaluate(
            fixture_cases()["perfect_match"],
            replace(synthetic_engine_result(), operatingMode=OperatingMode.SHADOW),
            FIXTURE_TIMESTAMP,
        )
    qa_evidence = replace(
        fixture_cases()["perfect_match"],
        datasetClassification=DatasetClassification.INTERNAL_QA,
    )
    qa_engine = replace(
        synthetic_engine_result(),
        datasetClassification=DatasetClassification.INTERNAL_QA,
    )
    with pytest.raises(ValueError, match="SYNTHETIC_RESEARCH"):
        evaluator.evaluate(qa_evidence, qa_engine, FIXTURE_TIMESTAMP)
