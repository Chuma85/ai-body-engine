from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
import pytest
from ai_body_engine.offline_evaluation.evaluator import evaluate_manifest
from ai_body_engine.offline_evaluation.manifest import EvaluationManifest, ManifestValidationError, deterministic_hash, integrity_payload, load_manifest
from ai_body_engine.offline_evaluation.report import markdown_report

FIXTURE=Path("tests/fixtures/offline_evaluation/approved_manifest.json")
def payload(): return json.loads(FIXTURE.read_text(encoding="utf-8"))
def resign(value): value["integrityHash"]=deterministic_hash(integrity_payload(value)); return value
def parse(value): return EvaluationManifest.from_dict(resign(value))

def test_fixture_is_valid_deterministic_and_offline():
    manifest=load_manifest(FIXTURE); first=evaluate_manifest(manifest); second=evaluate_manifest(manifest)
    assert first==second
    assert first["operatingMode"]=="OFFLINE_RESEARCH"
    assert first["acceptanceGate"]["autoPromoted"] is False
    assert first["acceptanceGate"]["runtimeModeChanged"] is False
    assert first["privacy"]["directDatabaseAccess"] is False
    assert "OFFLINE_RESEARCH" in markdown_report(first)

@pytest.mark.parametrize("mutation,message",[
    (lambda x:x.update(manifestVersion="bad"),"unsupported manifest"),
    (lambda x:x.update(taxonomyVersion="wrong"),"taxonomy mismatch"),
    (lambda x:x["measurementDefinitions"][0].update(unit="KG"),"incompatible definition"),
])
def test_invalid_contract_taxonomy_and_units(mutation,message):
    value=payload(); mutation(value)
    with pytest.raises(ManifestValidationError,match=message): parse(value)

def test_duplicate_case_rejected():
    value=payload(); value["engineDatasets"][0]["cases"].append(deepcopy(value["engineDatasets"][0]["cases"][0]))
    with pytest.raises(ManifestValidationError,match="duplicate case"): parse(value)

def test_subject_leakage_rejected():
    value=payload()
    for dataset in value["engineDatasets"]: dataset["cases"][1]["subjectLineageKey"]="lineage-001"
    with pytest.raises(ManifestValidationError,match="lineage leakage"): parse(value)

def test_missing_reference_and_provider_only_are_not_accuracy():
    value=payload(); case=value["engineDatasets"][0]["cases"][0]; case["approvedReferences"]=[]
    report=evaluate_manifest(parse(value)); assert report["engineVersions"][0]["approvedReferenceAccuracy"]["sampleCount"]==0
    report=evaluate_manifest(load_manifest(FIXTURE)); version=report["engineVersions"][0]
    assert version["providerAgreement"]["sampleCount"]==1
    assert version["manualReferenceAccuracy"]["sampleCount"]==1

def test_fit_outcome_is_association_not_cause():
    version=evaluate_manifest(load_manifest(FIXTURE))["engineVersions"][0]
    assert version["fitOutcomeAssociation"]["labelDistribution"]["PATTERN"]==1
    assert version["fitOutcomeAssociation"]["causalClaim"] is False

def test_confidence_calibration_and_missing_output():
    report=evaluate_manifest(load_manifest(FIXTURE)); latest=report["engineVersions"][1]
    assert latest["confidenceCalibration"][-1]["sampleCount"]==1
    assert latest["missingOutputRate"]==0.5

def test_regression_detection():
    value=payload(); value["engineDatasets"][1]["cases"][0]["predictions"][0]["value"]=110
    report=evaluate_manifest(parse(value),{"maximumRegressionMaeCm":0.5})
    assert report["regressionStatus"]=="REGRESSION_DETECTED"

def test_insufficient_sample_size():
    report=evaluate_manifest(load_manifest(FIXTURE))
    assert report["datasetSufficiency"]["sufficient"] is False
    assert report["acceptanceGate"]["recommendation"]=="INSUFFICIENT_EVIDENCE"

@pytest.mark.parametrize("key",["email","phone","address","signedUrl","rawProviderPayload","credential"])
def test_privacy_fields_rejected_recursively(key):
    value=payload(); value["engineDatasets"][0]["cases"][0][key]="forbidden"
    with pytest.raises(ManifestValidationError,match="prohibited privacy field"): EvaluationManifest.from_dict(value)

def test_ambiguous_definition_rejected():
    value=payload(); value["measurementDefinitions"][0]["canonicalKey"]="shoulder"
    with pytest.raises(ManifestValidationError,match="ambiguous measurement key"): parse(value)
