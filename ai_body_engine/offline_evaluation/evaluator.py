from __future__ import annotations
from collections import Counter, defaultdict
import math
from typing import Any, Callable
from .manifest import EvaluationManifest, EvaluationCase, Reference

EVALUATOR_VERSION="offline-evaluator/1.0.0"
DEFAULT_THRESHOLDS={"maeCm":3.0,"p95Cm":6.0,"minimumApprovedReferences":30,"minimumCoverage":0.8,"maximumRegressionMaeCm":0.5}

def evaluate_manifest(manifest:EvaluationManifest,thresholds:dict[str,float]|None=None)->dict[str,Any]:
    gates={**DEFAULT_THRESHOLDS,**(thresholds or {})}
    versions=[evaluate_dataset(dataset.engine_version,dataset.model_version,dataset.cases,gates) for dataset in manifest.engine_datasets]
    comparisons=compare_versions(versions,gates)
    latest=versions[-1]
    sufficiency=latest["manualReferenceAccuracy"]["sampleCount"]+latest["acceptedCanonicalAccuracy"]["sampleCount"]>=gates["minimumApprovedReferences"] and latest["coverage"]>=gates["minimumCoverage"]
    critical=sorted(key for key,value in latest["byMeasurement"].items() if value["p95"] is not None and value["p95"]>gates["p95Cm"])
    regression=any(item["regressionDetected"] for item in comparisons)
    recommendation=recommend(sufficiency,critical,regression,latest,gates)
    return {"reportSchemaVersion":"offline-evaluation-report/1.0.0","evaluatorVersion":EVALUATOR_VERSION,"operatingMode":"OFFLINE_RESEARCH","datasetVersion":manifest.dataset_version,"taxonomyVersion":manifest.taxonomy_version,"datasetSufficiency":{"sufficient":sufficiency,"minimumApprovedReferences":gates["minimumApprovedReferences"],"minimumCoverage":gates["minimumCoverage"]},"engineVersions":versions,"engineVersionComparisons":comparisons,"criticalMeasurementFailures":critical,"regressionStatus":"REGRESSION_DETECTED" if regression else "NO_REGRESSION_DETECTED","acceptanceGate":{"recommendation":recommendation,"autoPromoted":False,"runtimeModeChanged":False,"requiresAdministratorDecision":True,"thresholds":gates},"privacy":{"administratorApproved":True,"directDatabaseAccess":False,"personalIdentifiersIncluded":False},"provenanceHashes":list(manifest.provenance_hashes)}

def evaluate_dataset(engine_version:str,model_version:str,cases:tuple[EvaluationCase,...],gates:dict[str,float])->dict[str,Any]:
    evaluation=[case for case in cases if case.group=="EVALUATION"]
    observations:list[dict[str,Any]]=[]; missing=invalid=expected=0; source_counts:Counter[str]=Counter(); body_ranges:Counter[str]=Counter(); contexts:dict[str,Counter[str]]={key:Counter() for key in ("garmentCategory","fabricStretchCategory","intendedFit")}
    fit_labels:Counter[str]=Counter(); fit_measurement_associations=0
    for case in evaluation:
        body_ranges.update(case.body_range.values())
        for key in contexts:
            if key in case.garment_context: contexts[key][case.garment_context[key]]+=1
        predictions={item.canonical_key:item for item in case.predictions}
        for reference in case.references:
            source_counts[reference.source]+=1; expected+=1; prediction=predictions.get(reference.canonical_key)
            if prediction is None or prediction.value is None: missing+=1; continue
            if not math.isfinite(prediction.value): invalid+=1; continue
            signed=prediction.value-reference.value
            observations.append({"caseKey":case.case_key,"key":reference.canonical_key,"source":reference.source,"signed":signed,"absolute":abs(signed),"confidence":prediction.confidence,"context":case.garment_context})
        for outcome in case.fit_outcomes:
            fit_labels[outcome["attributedCause"]]+=1
            if outcome["attributedCause"]=="MEASUREMENT": fit_measurement_associations+=1
    approved=[x for x in observations if x["source"] in {"MANUAL_VERIFIED","ACCEPTED_CANONICAL"}]
    provider=[x for x in observations if x["source"]=="PROVIDER"]
    result:dict[str,Any]={"engineVersion":engine_version,"modelVersion":model_version,"caseCount":len(evaluation),"sampleCount":len(observations),"measurementCoverage":sorted({x["key"] for x in observations}),"sourceDistribution":dict(sorted(source_counts.items())),"bodyRangeCoverage":dict(sorted(body_ranges.items())),"coverage":ratio(len(observations),expected),"missingOutputRate":ratio(missing,expected),"invalidOutputRate":ratio(invalid,expected),"manualReferenceAccuracy":metric_set([x for x in observations if x["source"]=="MANUAL_VERIFIED"]),"acceptedCanonicalAccuracy":metric_set([x for x in observations if x["source"]=="ACCEPTED_CANONICAL"]),"providerAgreement":metric_set(provider),"approvedReferenceAccuracy":metric_set(approved),"fitOutcomeAssociation":{"labelDistribution":dict(sorted(fit_labels.items())),"measurementAttributedCount":fit_measurement_associations,"causalClaim":False},"confidenceCalibration":calibration(approved),"thresholdPassRates":threshold_pass_rates(approved,(1.0,2.0,3.0,5.0)),"byMeasurement":group_metrics(approved,lambda x:x["key"]),"byBodyRegion":group_metrics(approved,lambda x:body_region(x["key"])),"byEvidenceSource":group_metrics(observations,lambda x:x["source"]),"byGarmentCategory":group_metrics(approved,lambda x:x["context"].get("garmentCategory","UNAVAILABLE")),"byFabricStretchCategory":group_metrics(approved,lambda x:x["context"].get("fabricStretchCategory","UNAVAILABLE")),"byIntendedFit":group_metrics(approved,lambda x:x["context"].get("intendedFit","UNAVAILABLE"))}
    result["gateResults"]={"maePassed":result["approvedReferenceAccuracy"]["mae"] is not None and result["approvedReferenceAccuracy"]["mae"]<=gates["maeCm"],"p95Passed":result["approvedReferenceAccuracy"]["p95"] is not None and result["approvedReferenceAccuracy"]["p95"]<=gates["p95Cm"],"coveragePassed":result["coverage"]>=gates["minimumCoverage"]}
    return result

def metric_set(values:list[dict[str,Any]])->dict[str,Any]:
    absolute=sorted(x["absolute"] for x in values); signed=[x["signed"] for x in values]
    return {"sampleCount":len(values),"mae":mean(absolute),"medianAbsoluteError":percentile(absolute,.5),"rmse":round4(math.sqrt(sum(x*x for x in signed)/len(signed))) if signed else None,"signedBias":mean(signed),"p50":percentile(absolute,.5),"p75":percentile(absolute,.75),"p90":percentile(absolute,.9),"p95":percentile(absolute,.95)}
def group_metrics(values:list[dict[str,Any]],key:Callable[[dict[str,Any]],str])->dict[str,Any]:
    groups=defaultdict(list)
    for value in values: groups[key(value)].append(value)
    return {name:metric_set(items) for name,items in sorted(groups.items())}
def calibration(values:list[dict[str,Any]])->list[dict[str,Any]]:
    result=[]
    for low,high in ((0,.4),(.4,.6),(.6,.8),(.8,1.000001)):
        items=[x for x in values if x["confidence"] is not None and low<=x["confidence"]<high]; metrics=metric_set(items)
        result.append({"minimum":low,"maximum":min(high,1),"sampleCount":len(items),"mae":metrics["mae"],"withinThreeCmRate":ratio(sum(x["absolute"]<=3 for x in items),len(items)) if items else None})
    return result
def threshold_pass_rates(values:list[dict[str,Any]],thresholds:tuple[float,...])->dict[str,float|None]: return {str(value):ratio(sum(x["absolute"]<=value for x in values),len(values)) if values else None for value in thresholds}
def compare_versions(versions:list[dict[str,Any]],gates:dict[str,float])->list[dict[str,Any]]:
    result=[]
    for previous,current in zip(versions,versions[1:]):
        old=previous["approvedReferenceAccuracy"]["mae"]; new=current["approvedReferenceAccuracy"]["mae"]
        delta=round4(new-old) if old is not None and new is not None else None
        result.append({"baselineEngineVersion":previous["engineVersion"],"candidateEngineVersion":current["engineVersion"],"maeDeltaCm":delta,"coverageDelta":round4(current["coverage"]-previous["coverage"]),"regressionDetected":delta is not None and delta>gates["maximumRegressionMaeCm"]})
    return result
def recommend(sufficient:bool,critical:list[str],regression:bool,latest:dict[str,Any],gates:dict[str,float])->str:
    if not sufficient: return "INSUFFICIENT_EVIDENCE"
    if regression or critical or not latest["gateResults"]["maePassed"]: return "NOT_ELIGIBLE"
    if latest["approvedReferenceAccuracy"]["mae"] is not None and latest["approvedReferenceAccuracy"]["mae"]<=gates["maeCm"]*.6: return "CANDIDATE_FOR_HYBRID_EVALUATION"
    if latest["gateResults"]["p95Passed"]: return "CANDIDATE_FOR_ASSISTED_REVIEW"
    return "CONTINUE_SHADOW"
def body_region(key:str)->str: return {"HEIGHT":"FULL_BODY","WEIGHT":"FULL_BODY","SHOULDER_WIDTH":"SHOULDER_BACK","SHOULDER_LENGTH":"SHOULDER_BACK","CHEST":"TORSO","BUST":"TORSO","WAIST":"WAIST_HIP","ABDOMEN":"WAIST_HIP","HIP":"WAIST_HIP","NECK":"HEAD_NECK","SLEEVE_LENGTH":"ARM","ARM_LENGTH":"ARM","BICEP":"ARM","WRIST":"ARM","TORSO_LENGTH":"TORSO","INSEAM":"LEG","OUTSEAM":"LEG","THIGH":"LEG","KNEE":"LEG","CALF":"LEG","ANKLE":"LEG","TOP_LENGTH":"GARMENT_LENGTH","TROUSER_LENGTH":"GARMENT_LENGTH"}[key]
def mean(values:list[float])->float|None: return round4(sum(values)/len(values)) if values else None
def percentile(values:list[float],p:float)->float|None: return round4(values[min(len(values)-1,max(0,math.ceil(p*len(values))-1))]) if values else None
def ratio(part:int,whole:int)->float: return round4(part/whole) if whole else 0.0
def round4(value:float)->float: return round(value,4)
