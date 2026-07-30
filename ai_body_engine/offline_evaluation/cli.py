from __future__ import annotations
import argparse
from pathlib import Path
from .evaluator import evaluate_manifest
from .manifest import load_manifest
from .report import write_reports
def main()->int:
    parser=argparse.ArgumentParser(description="Evaluate an administrator-approved privacy-safe manifest in OFFLINE_RESEARCH.")
    parser.add_argument("manifest"); parser.add_argument("--output-dir",default="reports/offline_evaluation")
    args=parser.parse_args(); manifest=load_manifest(args.manifest); report=evaluate_manifest(manifest); output=Path(args.output_dir); output.mkdir(parents=True,exist_ok=True)
    write_reports(report,output/"evaluation-report.json",output/"evaluation-report.md")
    print(f"offline_evaluation dataset={manifest.dataset_version} recommendation={report['acceptanceGate']['recommendation']} personal_data=false mode=OFFLINE_RESEARCH")
    return 0
if __name__=="__main__": raise SystemExit(main())
