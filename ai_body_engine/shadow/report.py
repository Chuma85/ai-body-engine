from __future__ import annotations

from typing import Any

from .serializer import canonical_json


def json_report(metrics: dict[str, Any]) -> str:
    return (
        canonical_json(
            {
                "reportType": "OFFLINE_RESEARCH",
                "datasetClassification": "SYNTHETIC_RESEARCH",
                "metrics": metrics,
                "limitations": [
                    "Synthetic evidence only",
                    "Not a production readiness or fit-accuracy claim",
                ],
            }
        )
        + "\n"
    )


def markdown_report(metrics: dict[str, Any]) -> str:
    coverage, accuracy, reliability = (
        metrics["coverage"],
        metrics["accuracy"],
        metrics["reliability"],
    )
    return "\n".join(
        [
            "# Offline Shadow Analytics Report",
            "",
            "- Operating mode: `OFFLINE_RESEARCH`",
            "- Dataset: `SYNTHETIC_RESEARCH`",
            "- Customer impact: none",
            "",
            "## Coverage",
            "",
            f"- Evaluations: {coverage['totalEvaluations']}",
            f"- Coverage rate: {coverage['coverageRate']}",
            "",
            "## Accuracy",
            "",
            f"- Maximum absolute error: {accuracy['maximumAbsoluteError']}",
            f"- Within-tolerance rate: {accuracy['withinToleranceRate']}",
            "",
            "## Reliability",
            "",
            f"- Integrity failures: {reliability['integrityFailures']}",
            f"- Quarantined records: {reliability['quarantineCount']}",
            "",
            "## Known limitations",
            "",
            "Synthetic fixtures only. Thresholds are offline regression thresholds, not production fit tolerances. No provider connection or production-readiness claim.",
            "",
        ]
    )
