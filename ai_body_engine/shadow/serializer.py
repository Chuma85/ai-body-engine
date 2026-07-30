from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Protocol


def canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def deterministic_hash(payload: dict[str, Any]) -> str:
    return f"sha256:{sha256(canonical_json(payload).encode('utf-8')).hexdigest()}"


class ShadowComparisonSerializable(Protocol):
    def to_dict(self) -> dict[str, Any]: ...


def serialize(result: ShadowComparisonSerializable) -> str:
    return canonical_json(result.to_dict()) + "\n"


def write_json(result: ShadowComparisonSerializable, destination: str | Path) -> None:
    Path(destination).write_text(serialize(result), encoding="utf-8")
