from dataclasses import replace
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from ai_body_engine.shadow.analytics import aggregate, analytics_record
from ai_body_engine.shadow.envelope import ExecutionStatus, build_completed_envelope
from ai_body_engine.shadow.evaluator import ShadowEvaluator
from ai_body_engine.shadow.fixtures import (
    FIXTURE_TIMESTAMP,
    fixture_cases,
    synthetic_engine_result,
)
from ai_body_engine.shadow.manifest import TAXONOMY_VERSION, build_evidence_manifest
from ai_body_engine.shadow.report import json_report, markdown_report
from ai_body_engine.shadow.request import build_body_engine_request
from ai_body_engine.shadow.serializer import canonical_json
from ai_body_engine.shadow.store import DuplicateEvidenceError, LocalEvidenceStore
from ai_body_engine.shadow.tolerance import OfflineEvaluationTolerancePolicy


def stack(case="perfect_match", duration=10):
    evidence = fixture_cases()[case]
    manifest = build_evidence_manifest(evidence, FIXTURE_TIMESTAMP)
    request = build_body_engine_request(evidence, manifest)
    result = synthetic_engine_result()
    comparison = ShadowEvaluator().evaluate(evidence, result, FIXTURE_TIMESTAMP)
    envelope = build_completed_envelope(
        manifest,
        request,
        result,
        comparison,
        FIXTURE_TIMESTAMP,
        FIXTURE_TIMESTAMP,
        duration,
    )
    return evidence, manifest, request, envelope


def test_manifest_construction_determinism_and_privacy():
    _, first, _, _ = stack()
    _, second, _, _ = stack()
    assert first == second and first.fingerprint == second.fingerprint
    assert first.trainingEligible is False
    text = canonical_json(first.to_dict()).lower()
    for forbidden in (
        "email",
        "phone",
        "address",
        "photograph",
        "signedurl",
        "credential",
        "face",
    ):
        assert forbidden not in text


def test_manifest_fingerprint_changes_with_evidence_and_versions():
    _, first, _, _ = stack("perfect_match")
    _, changed, _, _ = stack("large_deviation")
    assert first.fingerprint != changed.fingerprint
    with pytest.raises(ValueError, match="integrity"):
        replace(first, normalizationVersion="changed")


@pytest.mark.parametrize(
    "name",
    [
        "evidence-manifest-v1.schema.json",
        "body-engine-request-v1.schema.json",
        "shadow-execution-envelope-v1.schema.json",
        "shadow-analytics-record-v1.schema.json",
    ],
)
def test_json_schemas(name):
    schema = json.loads((Path("schemas") / name).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    _, manifest, request, _ = stack()
    values = {
        "evidence-manifest-v1.schema.json": manifest.to_dict(),
        "body-engine-request-v1.schema.json": request.to_dict(),
        "shadow-execution-envelope-v1.schema.json": stack()[3].to_dict(),
        "shadow-analytics-record-v1.schema.json": analytics_record(
            stack()[3]
        ).to_dict(),
    }
    Draft202012Validator(schema).validate(values[name])


def test_request_manifest_linkage_and_mismatch_rejection():
    evidence, manifest, request, _ = stack()
    assert request.evidenceManifestFingerprint == manifest.fingerprint
    with pytest.raises(ValueError, match="taxonomy"):
        build_body_engine_request(
            evidence,
            replace(manifest, taxonomyVersion="changed", integrityHash="pending"),
        )
    with pytest.raises(ValueError, match="measurement fingerprint"):
        build_body_engine_request(fixture_cases()["large_deviation"], manifest)


def test_execution_envelope_integrity_lifecycle_and_visible_failures():
    _, _, _, envelope = stack("ambiguous_aliases")
    assert envelope.executionStatus is ExecutionStatus.COMPLETED
    assert envelope.verify_integrity()
    assert envelope.warnings
    assert envelope.comparison and envelope.comparison.taxonomyWarnings


def test_store_immutable_queries_integrity_and_quarantine(tmp_path):
    _, manifest, _, envelope = stack()
    store = LocalEvidenceStore(tmp_path)
    store.write(envelope)
    assert store.read(envelope.envelopeId)["envelopeId"] == envelope.envelopeId
    assert store.read_by_manifest_fingerprint(manifest.fingerprint)
    assert store.list_by_status("COMPLETED")
    assert store.list_by_evaluation_version(envelope.comparison.evaluationVersion)
    assert store.verify(envelope.envelopeId)
    assert (
        store.export_analytics(envelope)["datasetClassification"]
        == "SYNTHETIC_RESEARCH"
    )
    with pytest.raises(DuplicateEvidenceError):
        store.write(envelope)
    corrupt = replace(envelope, durationMs=999)
    path = store.write(corrupt)
    assert path.parent.name == "quarantine"


def test_store_path_traversal_rejected(tmp_path):
    store = LocalEvidenceStore(tmp_path)
    with pytest.raises(ValueError):
        store.read("../../secret")


def test_analytics_accuracy_missing_exclusion_and_no_fabricated_confidence():
    records = [
        analytics_record(stack("perfect_match")[3]),
        analytics_record(stack("large_deviation")[3]),
        analytics_record(stack("missing_measurements")[3]),
    ]
    metrics = aggregate(records)
    assert metrics["accuracy"]["maeByMeasurement"]["CHEST"] == 2.666667
    assert metrics["accuracy"]["medianAbsoluteErrorByMeasurement"]["CHEST"] == 0
    assert metrics["coverage"]["missingReferenceRate"] > 0
    empty = replace(records[0], confidenceValues=(), confidenceErrorPairs=())
    assert aggregate([empty])["confidence"]["meanConfidence"] is None


def test_confidence_calibration_grouping_and_restricted_grouping():
    record = analytics_record(stack("large_deviation")[3], "OUTSIDE")
    metrics = aggregate([record])
    assert metrics["confidence"]["distribution"]["MEDIUM"] == 2
    assert aggregate([record], "engineVersion")["groups"]
    assert aggregate([record], "canonicalMeasurement")["groups"]
    with pytest.raises(ValueError, match="personal"):
        aggregate([record], "demographic")


def test_unit_failure_tolerance_policy_and_reports_are_stable():
    record = analytics_record(stack("ambiguous_aliases")[3])
    metrics = aggregate([record])
    assert metrics["reliability"]["taxonomyFailures"] == 1
    threshold = OfflineEvaluationTolerancePolicy().threshold("CHEST")
    assert (
        threshold.absoluteTolerance == 1 and "not a production" in threshold.rationale
    )
    with pytest.raises(ValueError):
        OfflineEvaluationTolerancePolicy().threshold("UNKNOWN")
    assert json_report(metrics) == json_report(metrics)
    assert markdown_report(metrics) == markdown_report(metrics)
    assert "OFFLINE_RESEARCH" in json_report(metrics)
