from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Iterable

from ai_body_engine.contracts.body_engine_result_v1 import (
    AMBIGUOUS_KEYS,
    BodyEngineResultV1,
    CANONICAL_MEASUREMENTS,
    ContractValidationError,
    Measurement,
    normalize_value,
    resolve_measurement_key,
)

from .evidence import NormalizedMeasurementEvidence


class ComparisonStatus(str, Enum):
    MATCH = "MATCH"
    WITHIN_TOLERANCE = "WITHIN_TOLERANCE"
    OUTSIDE_TOLERANCE = "OUTSIDE_TOLERANCE"
    MISSING_PROVIDER = "MISSING_PROVIDER"
    MISSING_ENGINE = "MISSING_ENGINE"
    UNMAPPED = "UNMAPPED"
    AMBIGUOUS = "AMBIGUOUS"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class MeasurementComparison:
    sourceKey: str
    canonicalKey: str | None
    providerValue: float | None
    engineValue: float | None
    absoluteDifference: float | None
    percentageDifference: float | None
    normalizedUnit: str | None
    mappingStatus: str
    providerConfidence: float | None
    engineConfidence: float | None
    comparisonStatus: ComparisonStatus
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["comparisonStatus"] = self.comparisonStatus.value
        payload["warnings"] = list(self.warnings)
        return payload


@dataclass(frozen=True)
class ComparisonPolicy:
    lengthTolerance: float = 1.0
    massTolerance: float = 0.5

    def tolerance_for(self, canonical_key: str) -> float:
        return (
            self.massTolerance
            if CANONICAL_MEASUREMENTS[canonical_key][2] == "KG"
            else self.lengthTolerance
        )


def compare_measurements(
    provider_measurements: Iterable[NormalizedMeasurementEvidence],
    engine_result: BodyEngineResultV1,
    policy: ComparisonPolicy = ComparisonPolicy(),
) -> tuple[MeasurementComparison, ...]:
    engine_by_key = {item.canonicalKey: item for item in engine_result.measurements}
    mapped: dict[str, tuple[NormalizedMeasurementEvidence, float]] = {}
    blocked_keys: set[str] = set()
    rejected: list[MeasurementComparison] = []

    for item in provider_measurements:
        token = item.sourceKey.strip().lower().replace("-", "_").replace(" ", "_")
        try:
            key = resolve_measurement_key(item.sourceKey)
        except ContractValidationError:
            status = (
                ComparisonStatus.AMBIGUOUS
                if token in AMBIGUOUS_KEYS
                else ComparisonStatus.UNKNOWN
            )
            rejected.append(_rejected(item, status))
            continue
        if item.value is None:
            rejected.append(_missing_value(item, key, engine_by_key.get(key)))
            continue
        try:
            normalized = normalize_value(item.value, item.unit, key)
        except ContractValidationError as error:
            rejected.append(_unmapped(item, key, str(error)))
            continue
        if key in blocked_keys:
            rejected.append(
                _unmapped(
                    item,
                    key,
                    f"multiple provider measurements map to {key}; comparison blocked",
                )
            )
            continue
        if key in mapped:
            previous, _ = mapped.pop(key)
            blocked_keys.add(key)
            warning = f"multiple provider measurements map to {key}; comparison blocked"
            rejected.extend(
                (_unmapped(previous, key, warning), _unmapped(item, key, warning))
            )
            continue
        mapped[key] = (item, normalized)

    comparisons = [
        _compare(key, provider, value, engine_by_key.get(key), policy)
        for key, (provider, value) in mapped.items()
    ]
    for key, engine in engine_by_key.items():
        if key not in mapped and not any(item.canonicalKey == key for item in rejected):
            comparisons.append(_missing_provider(engine))
    return tuple(sorted((*comparisons, *rejected), key=_sort_key))


def _compare(
    key: str,
    provider: NormalizedMeasurementEvidence,
    provider_value: float,
    engine: Measurement | None,
    policy: ComparisonPolicy,
) -> MeasurementComparison:
    unit = CANONICAL_MEASUREMENTS[key][2]
    if engine is None:
        return MeasurementComparison(
            provider.sourceKey,
            key,
            provider_value,
            None,
            None,
            None,
            unit,
            "MAPPED",
            provider.confidence,
            None,
            ComparisonStatus.MISSING_ENGINE,
        )
    difference = round(abs(provider_value - engine.value), 4)
    percentage = (
        None
        if provider_value == 0
        else round(difference / abs(provider_value) * 100, 4)
    )
    status = (
        ComparisonStatus.MATCH
        if difference == 0
        else (
            ComparisonStatus.WITHIN_TOLERANCE
            if difference <= policy.tolerance_for(key)
            else ComparisonStatus.OUTSIDE_TOLERANCE
        )
    )
    return MeasurementComparison(
        provider.sourceKey,
        key,
        provider_value,
        engine.value,
        difference,
        percentage,
        unit,
        "MAPPED",
        provider.confidence,
        engine.confidence.score,
        status,
    )


def _missing_provider(engine: Measurement) -> MeasurementComparison:
    return MeasurementComparison(
        "",
        engine.canonicalKey,
        None,
        engine.value,
        None,
        None,
        engine.unit,
        "NOT_PRESENT",
        None,
        engine.confidence.score,
        ComparisonStatus.MISSING_PROVIDER,
    )


def _missing_value(
    item: NormalizedMeasurementEvidence, key: str, engine: Measurement | None
) -> MeasurementComparison:
    return MeasurementComparison(
        item.sourceKey,
        key,
        None,
        None if engine is None else engine.value,
        None,
        None,
        CANONICAL_MEASUREMENTS[key][2],
        "MAPPED",
        item.confidence,
        None if engine is None else engine.confidence.score,
        ComparisonStatus.MISSING_PROVIDER,
        ("provider value is missing",),
    )


def _rejected(
    item: NormalizedMeasurementEvidence, status: ComparisonStatus
) -> MeasurementComparison:
    return MeasurementComparison(
        item.sourceKey,
        None,
        None,
        None,
        None,
        None,
        None,
        "REJECTED",
        item.confidence,
        None,
        status,
        (f"{status.value.lower()} measurement mapping rejected",),
    )


def _unmapped(
    item: NormalizedMeasurementEvidence, key: str, warning: str
) -> MeasurementComparison:
    return MeasurementComparison(
        item.sourceKey,
        key,
        None,
        None,
        None,
        None,
        CANONICAL_MEASUREMENTS[key][2],
        "REJECTED",
        item.confidence,
        None,
        ComparisonStatus.UNMAPPED,
        (warning,),
    )


def _sort_key(item: MeasurementComparison) -> tuple[str, str, str]:
    return (item.canonicalKey or "~", item.sourceKey, item.comparisonStatus.value)
