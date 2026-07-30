from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_body_engine.contracts.body_engine_result_v1 import DatasetClassification


def audit(path: Path = Path("dataset_registry/datasets.json")) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    allowed = {item.value for item in DatasetClassification}
    errors: list[str] = []
    for index, dataset in enumerate(payload.get("datasets", [])):
        prefix = f"datasets[{index}]"
        if dataset.get("classification") not in allowed:
            errors.append(f"{prefix} has no valid explicit classification")
        if dataset.get("training_eligible") is not False:
            errors.append(f"{prefix} must default training_eligible=false")
    return errors


if __name__ == "__main__":
    failures = audit()
    if failures:
        print("\n".join(failures))
        sys.exit(1)
    print("Dataset classification audit passed.")
