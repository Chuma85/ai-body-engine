from __future__ import annotations
from dataclasses import dataclass
import hashlib, json, math, re
from pathlib import Path
from typing import Any
from ai_body_engine.contracts.body_engine_result_v1 import CANONICAL_MEASUREMENTS, ContractValidationError, normalize_value, resolve_measurement_key

MANIFEST_VERSION="body-engine-offline-evaluation/1.0.0"
TAXONOMY_VERSION="canonical-measurement/1.0.0"
APPROVED_AUTHORIZATIONS={"ADMIN_APPROVED_EVALUATION_ONLY"}
APPROVED_CONSENT={"EVALUATION_AUTHORIZED","NOT_REQUIRED_SYNTHETIC"}
EVIDENCE_SOURCES={"MANUAL_VERIFIED","ACCEPTED_CANONICAL","PROVIDER","FIT_OUTCOME"}
PROHIBITED_KEY=re.compile(r"(name|email|phone|address|credential|password|secret|token|api.?key|signed.?url|raw.*provider|raw.*image|photo|image.*bytes|session|storage.?key|local.?path)",re.I)
SAFE_KEY=re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{2,127}")
SHA256=re.compile(r"sha256:[a-f0-9]{64}")
class ManifestValidationError(ValueError): pass

@dataclass(frozen=True)
class Definition: canonical_key:str; unit:str; body_region:str; definition_id:str
@dataclass(frozen=True)
class Reference: canonical_key:str; value:float; unit:str; source:str; confidence:float|None; definition_id:str
@dataclass(frozen=True)
class Prediction: canonical_key:str; value:float|None; unit:str; confidence:float|None; definition_id:str
@dataclass(frozen=True)
class EvaluationCase:
    case_key:str; subject_lineage_key:str; group:str; references:tuple[Reference,...]; predictions:tuple[Prediction,...]
    garment_context:dict[str,str]; fit_outcomes:tuple[dict[str,Any],...]; exclusions:tuple[str,...]; provenance_hashes:tuple[str,...]; body_range:dict[str,str]
@dataclass(frozen=True)
class EngineDataset: engine_version:str; model_version:str; cases:tuple[EvaluationCase,...]
@dataclass(frozen=True)
class EvaluationManifest:
    manifest_version:str; dataset_version:str; taxonomy_version:str; authorization_classification:str; consent_classification:str
    definitions:tuple[Definition,...]; evidence_source_classifications:tuple[str,...]; engine_datasets:tuple[EngineDataset,...]
    exclusions:tuple[str,...]; provenance_hashes:tuple[str,...]; approved_by_reference:str; integrity_hash:str
    @classmethod
    def from_dict(cls,payload:dict[str,Any])->"EvaluationManifest":
        reject_privacy_fields(payload)
        require_exact_keys(payload,{"manifestVersion","datasetVersion","taxonomyVersion","authorizationClassification","consentClassification","measurementDefinitions","evidenceSourceClassifications","engineDatasets","exclusions","provenanceHashes","approvedByReference","integrityHash"},"manifest")
        if payload["manifestVersion"]!=MANIFEST_VERSION: raise ManifestValidationError("unsupported manifest version")
        if payload["taxonomyVersion"]!=TAXONOMY_VERSION: raise ManifestValidationError("taxonomy mismatch")
        if payload["authorizationClassification"] not in APPROVED_AUTHORIZATIONS: raise ManifestValidationError("dataset is not administrator-approved for evaluation")
        if payload["consentClassification"] not in APPROVED_CONSENT: raise ManifestValidationError("consent classification is not approved")
        definitions=tuple(parse_definition(row) for row in require_list(payload["measurementDefinitions"],"measurementDefinitions"))
        if not definitions or len({x.canonical_key for x in definitions})!=len(definitions): raise ManifestValidationError("measurement definitions must be non-empty and unique")
        sources=tuple(require_string(x,"evidence source") for x in require_list(payload["evidenceSourceClassifications"],"evidenceSourceClassifications"))
        if not sources or any(x not in EVIDENCE_SOURCES for x in sources): raise ManifestValidationError("unknown evidence-source classification")
        datasets=tuple(parse_engine_dataset(row,definitions,set(sources)) for row in require_list(payload["engineDatasets"],"engineDatasets"))
        if not datasets or len({(x.engine_version,x.model_version) for x in datasets})!=len(datasets): raise ManifestValidationError("engine datasets must be non-empty and version-unique")
        validate_lineage(datasets)
        manifest=cls(payload["manifestVersion"],safe_key(payload["datasetVersion"],"datasetVersion"),payload["taxonomyVersion"],payload["authorizationClassification"],payload["consentClassification"],definitions,sources,datasets,string_tuple(payload["exclusions"],"exclusions"),hash_tuple(payload["provenanceHashes"],"provenanceHashes"),safe_key(payload["approvedByReference"],"approvedByReference"),valid_hash(payload["integrityHash"]))
        if manifest.integrity_hash!=deterministic_hash(integrity_payload(payload)): raise ManifestValidationError("manifest integrity hash mismatch")
        return manifest

def parse_definition(row:Any)->Definition:
    obj=require_dict(row,"measurement definition"); require_exact_keys(obj,{"canonicalKey","unit","bodyRegion","definitionId"},"measurement definition")
    key=canonical(obj["canonicalKey"]); expected=CANONICAL_MEASUREMENTS[key]
    if obj["unit"]!=expected[2] or obj["bodyRegion"]!=expected[1]: raise ManifestValidationError(f"incompatible definition for {key}")
    return Definition(key,obj["unit"],obj["bodyRegion"],safe_key(obj["definitionId"],"definitionId"))
def parse_engine_dataset(row:Any,definitions:tuple[Definition,...],sources:set[str])->EngineDataset:
    obj=require_dict(row,"engine dataset"); require_exact_keys(obj,{"engineVersion","modelVersion","cases"},"engine dataset")
    cases=tuple(parse_case(x,definitions,sources) for x in require_list(obj["cases"],"cases"))
    if len([x.case_key for x in cases])!=len({x.case_key for x in cases}): raise ManifestValidationError("duplicate case key within engine dataset")
    return EngineDataset(safe_key(obj["engineVersion"],"engineVersion"),safe_key(obj["modelVersion"],"modelVersion"),cases)
def parse_case(row:Any,definitions:tuple[Definition,...],sources:set[str])->EvaluationCase:
    obj=require_dict(row,"case"); require_exact_keys(obj,{"caseKey","subjectLineageKey","group","approvedReferences","predictions","garmentContext","fitOutcomes","exclusions","provenanceHashes","bodyRange"},"case")
    group=require_string(obj["group"],"group")
    if group not in {"TRAIN","EVALUATION"}: raise ManifestValidationError("case group must be TRAIN or EVALUATION")
    defs={x.canonical_key:x for x in definitions}; refs=tuple(parse_reference(x,defs,sources) for x in require_list(obj["approvedReferences"],"approvedReferences")); preds=tuple(parse_prediction(x,defs) for x in require_list(obj["predictions"],"predictions"))
    unique_measurements(refs,"reference"); unique_measurements(preds,"prediction")
    return EvaluationCase(safe_key(obj["caseKey"],"caseKey"),safe_key(obj["subjectLineageKey"],"subjectLineageKey"),group,refs,preds,category_dict(obj["garmentContext"],{"garmentCategory","fabricStretchCategory","intendedFit"}),tuple(parse_fit(x) for x in require_list(obj["fitOutcomes"],"fitOutcomes")),string_tuple(obj["exclusions"],"exclusions"),hash_tuple(obj["provenanceHashes"],"provenanceHashes"),category_dict(obj["bodyRange"],{"heightBand","bodyRangeBand"}))
def parse_reference(row:Any,defs:dict[str,Definition],sources:set[str])->Reference:
    obj=require_dict(row,"reference"); require_exact_keys(obj,{"canonicalKey","value","unit","source","confidence","definitionId"},"reference")
    key,value,confidence,definition=measurement(obj,defs,False); source=require_string(obj["source"],"source")
    if source not in sources: raise ManifestValidationError("reference source is not authorized by manifest")
    return Reference(key,value,definition.unit,source,confidence,definition.definition_id)
def parse_prediction(row:Any,defs:dict[str,Definition])->Prediction:
    obj=require_dict(row,"prediction"); require_exact_keys(obj,{"canonicalKey","value","unit","confidence","definitionId"},"prediction")
    key,value,confidence,definition=measurement(obj,defs,True); return Prediction(key,value,definition.unit,confidence,definition.definition_id)
def measurement(obj:dict[str,Any],defs:dict[str,Definition],missing:bool):
    key=canonical(obj["canonicalKey"]); definition=defs.get(key)
    if not definition or obj["definitionId"]!=definition.definition_id: raise ManifestValidationError(f"ambiguous or incompatible definition for {key}")
    raw=obj["value"]
    if raw is None and missing: value=None
    elif not number(raw): raise ManifestValidationError(f"invalid value for {key}")
    else:
        try: value=normalize_value(float(raw),require_string(obj["unit"],"unit"),key)
        except ContractValidationError as error: raise ManifestValidationError(str(error)) from error
    confidence=obj["confidence"]
    if confidence is not None and (not number(confidence) or not 0<=confidence<=1): raise ManifestValidationError("confidence must be between zero and one")
    return key,value,float(confidence) if confidence is not None else None,definition
def parse_fit(row:Any)->dict[str,Any]:
    obj=require_dict(row,"fit outcome"); require_exact_keys(obj,{"version","measurementKey","label","attributedCause","outcome","alterationAmountCm"},"fit outcome")
    if obj["attributedCause"] not in {"MEASUREMENT","PATTERN","EASE","CONSTRUCTION","FABRIC_BEHAVIOUR","UNKNOWN"}: raise ManifestValidationError("unknown fit outcome attribution")
    result=dict(obj); result["version"]=safe_key(obj["version"],"fit outcome version")
    if obj["measurementKey"] is not None: result["measurementKey"]=canonical(obj["measurementKey"])
    if obj["alterationAmountCm"] is not None and not number(obj["alterationAmountCm"]): raise ManifestValidationError("invalid alteration amount")
    return result
def validate_lineage(datasets:tuple[EngineDataset,...])->None:
    groups:dict[str,set[str]]={}; cases:dict[str,str]={}
    for dataset in datasets:
        for case in dataset.cases:
            groups.setdefault(case.subject_lineage_key,set()).add(case.group)
            if cases.setdefault(case.case_key,case.subject_lineage_key)!=case.subject_lineage_key: raise ManifestValidationError("case key changes subject lineage between engine versions")
    if any(len(x)>1 for x in groups.values()): raise ManifestValidationError("subject lineage leakage between TRAIN and EVALUATION groups")
def load_manifest(path:str|Path)->EvaluationManifest:
    try: payload=json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError) as error: raise ManifestValidationError("manifest cannot be read as JSON") from error
    return EvaluationManifest.from_dict(require_dict(payload,"manifest"))
def deterministic_hash(value:Any)->str: return "sha256:"+hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
def integrity_payload(payload:dict[str,Any])->dict[str,Any]: result=json.loads(json.dumps(payload)); result.pop("integrityHash",None); return result
def reject_privacy_fields(value:Any,path="root"):
    if isinstance(value,dict):
        for key,item in value.items():
            if PROHIBITED_KEY.search(str(key)): raise ManifestValidationError(f"prohibited privacy field at {path}.{key}")
            reject_privacy_fields(item,f"{path}.{key}")
    elif isinstance(value,list):
        for i,item in enumerate(value): reject_privacy_fields(item,f"{path}[{i}]")
def canonical(value:Any)->str:
    try: return resolve_measurement_key(require_string(value,"canonicalKey"))
    except ContractValidationError as error: raise ManifestValidationError(str(error)) from error
def require_exact_keys(value:dict[str,Any],expected:set[str],label:str):
    if set(value)!=expected: raise ManifestValidationError(f"{label} fields are invalid")
def require_dict(value:Any,label:str)->dict[str,Any]:
    if not isinstance(value,dict): raise ManifestValidationError(f"{label} must be an object")
    return value
def require_list(value:Any,label:str)->list[Any]:
    if not isinstance(value,list): raise ManifestValidationError(f"{label} must be a list")
    return value
def require_string(value:Any,label:str)->str:
    if not isinstance(value,str) or not value.strip(): raise ManifestValidationError(f"{label} must be a non-empty string")
    return value
def safe_key(value:Any,label:str)->str:
    text=require_string(value,label)
    if not SAFE_KEY.fullmatch(text): raise ManifestValidationError(f"{label} must be an opaque safe key")
    return text
def valid_hash(value:Any)->str:
    text=require_string(value,"provenance hash")
    if not SHA256.fullmatch(text): raise ManifestValidationError("provenance hash must be sha256")
    return text
def string_tuple(value:Any,label:str)->tuple[str,...]: return tuple(require_string(x,label) for x in require_list(value,label))
def hash_tuple(value:Any,label:str)->tuple[str,...]:
    result=tuple(valid_hash(x) for x in require_list(value,label))
    if not result: raise ManifestValidationError(f"{label} cannot be empty")
    return result
def category_dict(value:Any,allowed:set[str])->dict[str,str]:
    obj=require_dict(value,"category metadata")
    if not set(obj).issubset(allowed): raise ManifestValidationError("unauthorized category metadata")
    return {k:safe_key(v,k) for k,v in obj.items()}
def unique_measurements(values:tuple[Any,...],label:str):
    keys=[x.canonical_key for x in values]
    if len(keys)!=len(set(keys)): raise ManifestValidationError(f"duplicate {label} measurement")
def number(value:Any)->bool: return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
