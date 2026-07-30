from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from statistics import mean, median
from typing import Any, Iterable

from .comparator import ComparisonStatus
from .envelope import ExecutionStatus, ShadowExecutionEnvelopeV1
from .serializer import deterministic_hash


ANALYTICS_SCHEMA_VERSION = "shadow-analytics-record/1.0.0"


@dataclass(frozen=True)
class ShadowAnalyticsRecordV1:
    analyticsSchemaVersion: str
    manifestFingerprint: str
    comparisonFingerprint: str | None
    engineVersion: str | None
    taxonomyVersion: str
    normalizationVersion: str
    datasetClassification: str
    providerCode: str | None
    status: str
    counts: dict[str, int]
    absoluteErrors: dict[str, tuple[float, ...]]
    percentageErrors: dict[str, tuple[float, ...]]
    confidenceValues: tuple[float, ...]
    confidenceErrorPairs: tuple[tuple[float, float], ...]
    processingDurationMs: int | None
    warningCount: int
    evaluationTimestamp: str | None
    integrityStatus: str
    syntheticFixtureCategory: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))


def analytics_record(
    envelope: ShadowExecutionEnvelopeV1, fixture_category: str | None = None
) -> ShadowAnalyticsRecordV1:
    comparison = envelope.comparison
    items = () if comparison is None else comparison.comparisons
    statuses = Counter(item.comparisonStatus.value for item in items)
    errors: dict[str, list[float]] = defaultdict(list)
    percentages: dict[str, list[float]] = defaultdict(list)
    confidences: list[float] = []
    pairs: list[tuple[float, float]] = []
    for item in items:
        if item.canonicalKey and item.absoluteDifference is not None:
            errors[item.canonicalKey].append(item.absoluteDifference)
            if item.percentageDifference is not None:
                percentages[item.canonicalKey].append(item.percentageDifference)
            confidence = (
                item.engineConfidence
                if item.engineConfidence is not None
                else item.providerConfidence
            )
            if confidence is not None:
                confidences.append(confidence)
                pairs.append((confidence, item.absoluteDifference))
    comparable = sum(
        statuses[name] for name in ("MATCH", "WITHIN_TOLERANCE", "OUTSIDE_TOLERANCE")
    )
    counts = {name.lower(): statuses[name] for name in ComparisonStatus._member_names_}
    counts["totalComparableMeasurements"] = comparable
    return ShadowAnalyticsRecordV1(
        ANALYTICS_SCHEMA_VERSION,
        envelope.evidenceManifest.fingerprint,
        envelope.comparisonFingerprint,
        None if envelope.result is None else envelope.result.engineVersion,
        envelope.evidenceManifest.taxonomyVersion,
        envelope.evidenceManifest.normalizationVersion,
        envelope.evidenceManifest.datasetClassification,
        envelope.evidenceManifest.providerIdentity,
        envelope.executionStatus.value,
        counts,
        {key: tuple(values) for key, values in sorted(errors.items())},
        {key: tuple(values) for key, values in sorted(percentages.items())},
        tuple(confidences),
        tuple(pairs),
        envelope.durationMs,
        len(envelope.warnings),
        envelope.completedAt,
        "VALID" if envelope.verify_integrity() else "INVALID",
        fixture_category,
    )


def aggregate(
    records: Iterable[ShadowAnalyticsRecordV1], group_by: str | None = None
) -> dict[str, Any]:
    rows = list(records)
    allowed = {
        None,
        "engineVersion",
        "normalizationVersion",
        "taxonomyVersion",
        "providerCode",
        "syntheticFixtureCategory",
        "canonicalMeasurement",
    }
    if group_by not in allowed:
        raise ValueError("personal or unsupported analytics grouping rejected")
    if group_by:
        groups: dict[str, list[ShadowAnalyticsRecordV1]] = defaultdict(list)
        if group_by == "canonicalMeasurement":
            for row in rows:
                for key in row.absoluteErrors:
                    groups[key].append(row)
        else:
            for row in rows:
                groups[str(getattr(row, group_by))].append(row)
        return {
            "groupBy": group_by,
            "groups": {
                key: _aggregate(
                    value, key if group_by == "canonicalMeasurement" else None
                )
                for key, value in sorted(groups.items())
            },
        }
    return _aggregate(rows)


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _aggregate(
    rows: list[ShadowAnalyticsRecordV1], measurement: str | None = None
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    errors: dict[str, list[float]] = defaultdict(list)
    percentages: dict[str, list[float]] = defaultdict(list)
    confidence_pairs: list[tuple[float, float]] = []
    latencies: list[int] = []
    for row in rows:
        counts.update(row.counts)
        for key, values in row.absoluteErrors.items():
            if measurement is None or key == measurement:
                errors[key].extend(values)
        for key, values in row.percentageErrors.items():
            if measurement is None or key == measurement:
                percentages[key].extend(values)
        confidence_pairs.extend(row.confidenceErrorPairs)
        if row.processingDurationMs is not None:
            latencies.append(row.processingDurationMs)
    comparable = counts["totalComparableMeasurements"]
    total_slots = (
        comparable
        + counts["MISSING_ENGINE".lower()]
        + counts["MISSING_PROVIDER".lower()]
    )
    bands: dict[str, list[float]] = {"LOW": [], "MEDIUM": [], "HIGH": []}
    for confidence, error in confidence_pairs:
        bands[
            "HIGH" if confidence >= 0.85 else "MEDIUM" if confidence >= 0.6 else "LOW"
        ].append(error)
    payload = {
        "coverage": {
            "totalEvaluations": len(rows),
            "completedEvaluations": sum(
                row.status == ExecutionStatus.COMPLETED.value for row in rows
            ),
            "failedEvaluations": sum(row.status.startswith("FAILED_") for row in rows),
            "comparableMeasurementCount": comparable,
            "coverageRate": _rate(comparable, total_slots),
            "missingEngineRate": _rate(counts["missing_engine"], total_slots),
            "missingReferenceRate": _rate(counts["missing_provider"], total_slots),
            "unknownMappingRate": _rate(
                counts["unknown"], max(1, sum(counts.values()))
            ),
            "ambiguousMappingRate": _rate(
                counts["ambiguous"], max(1, sum(counts.values()))
            ),
        },
        "accuracy": {
            "maeByMeasurement": {
                key: round(mean(values), 6)
                for key, values in sorted(errors.items())
                if values
            },
            "medianAbsoluteErrorByMeasurement": {
                key: round(median(values), 6)
                for key, values in sorted(errors.items())
                if values
            },
            "maximumAbsoluteError": max(
                (value for values in errors.values() for value in values), default=None
            ),
            "meanPercentageErrorByMeasurement": {
                key: round(mean(values), 6)
                for key, values in sorted(percentages.items())
                if values
            },
            "withinToleranceRate": _rate(
                counts["match"] + counts["within_tolerance"], comparable
            ),
            "outsideToleranceRate": _rate(counts["outside_tolerance"], comparable),
        },
        "confidence": {
            "meanConfidence": (
                round(mean(c for c, _ in confidence_pairs), 6)
                if confidence_pairs
                else None
            ),
            "distribution": {key: len(values) for key, values in bands.items()},
            "calibration": {
                key: {
                    "count": len(values),
                    "meanAbsoluteError": round(mean(values), 6) if values else None,
                }
                for key, values in bands.items()
            },
        },
        "reliability": {
            "unitConversionFailures": counts["unmapped"],
            "taxonomyFailures": counts["unknown"] + counts["ambiguous"],
            "serializationFailures": 0,
            "integrityFailures": sum(row.integrityStatus != "VALID" for row in rows),
            "quarantineCount": sum(
                row.status == ExecutionStatus.QUARANTINED.value for row in rows
            ),
            "deterministicDuplicateCount": len(rows)
            - len(
                {
                    row.manifestFingerprint + str(row.comparisonFingerprint)
                    for row in rows
                }
            ),
            "latencyMs": {
                "mean": round(mean(latencies), 3) if latencies else None,
                "median": median(latencies) if latencies else None,
                "maximum": max(latencies) if latencies else None,
            },
        },
    }
    payload["reportFingerprint"] = deterministic_hash(payload)
    return payload
