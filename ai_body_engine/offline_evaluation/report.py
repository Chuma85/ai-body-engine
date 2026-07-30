from __future__ import annotations
import json
from pathlib import Path
from typing import Any

def write_reports(report:dict[str,Any],json_path:str|Path,markdown_path:str|Path)->None:
    Path(json_path).write_text(json.dumps(report,sort_keys=True,indent=2,ensure_ascii=True)+"\n",encoding="utf-8")
    Path(markdown_path).write_text(markdown_report(report),encoding="utf-8")
def markdown_report(report:dict[str,Any])->str:
    lines=["# AI Body Engine Offline Evaluation Report","",f"- Dataset: `{report['datasetVersion']}`",f"- Taxonomy: `{report['taxonomyVersion']}`","- Operating mode: `OFFLINE_RESEARCH`",f"- Sufficiency: **{report['datasetSufficiency']['sufficient']}**",f"- Regression: **{report['regressionStatus']}**",f"- Recommendation: **{report['acceptanceGate']['recommendation']}**","- Runtime mode changed: **False**","","## Engine versions",""]
    for version in report["engineVersions"]:
        metrics=version["approvedReferenceAccuracy"]
        lines.extend([f"### {version['engineVersion']} / {version['modelVersion']}","",f"- Evaluation cases: {version['caseCount']}",f"- Approved-reference samples: {metrics['sampleCount']}",f"- MAE: {display(metrics['mae'])} cm",f"- P95 absolute error: {display(metrics['p95'])} cm",f"- Coverage: {version['coverage']:.1%}",f"- Missing-output rate: {version['missingOutputRate']:.1%}","", "Provider values are reported as agreement, verified manual/canonical values as accuracy, and fit labels as non-causal associations.",""])
    return "\n".join(lines)+"\n"
def display(value:Any)->str: return "unavailable" if value is None else f"{value:.4f}"
