from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .envelope import ShadowExecutionEnvelopeV1
from .serializer import canonical_json, deterministic_hash


class DuplicateEvidenceError(FileExistsError):
    pass


class LocalEvidenceStore:
    """Immutable, local-filesystem evidence storage. No transport or cloud client."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.records = self.root / "records"
        self.quarantine = self.root / "quarantine"
        self.records.mkdir(parents=True, exist_ok=True)
        self.quarantine.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, directory: Path, envelope_id: str) -> Path:
        if not envelope_id.startswith("envelope:") or not all(
            c in "0123456789abcdef" for c in envelope_id[9:]
        ):
            raise ValueError("invalid envelope id")
        path = (directory / f"{envelope_id[9:]}.json").resolve()
        if directory.resolve() not in path.parents:
            raise ValueError("path traversal rejected")
        return path

    def write(self, envelope: ShadowExecutionEnvelopeV1) -> Path:
        if not envelope.verify_integrity():
            return self.quarantine_record(
                envelope.to_dict(), envelope.envelopeId, "integrity mismatch"
            )
        target = self._safe_path(self.records, envelope.envelopeId)
        if target.exists():
            raise DuplicateEvidenceError(envelope.envelopeId)
        data = canonical_json(envelope.to_dict()) + "\n"
        fd, temporary = tempfile.mkstemp(dir=self.records, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return target

    def read(self, envelope_id: str) -> dict[str, Any]:
        return json.loads(
            self._safe_path(self.records, envelope_id).read_text(encoding="utf-8")
        )

    def list_by_status(self, status: str) -> list[dict[str, Any]]:
        return [row for row in self._all() if row.get("executionStatus") == status]

    def list_by_evaluation_version(self, version: str) -> list[dict[str, Any]]:
        return [
            row
            for row in self._all()
            if (row.get("comparison") or {}).get("evaluationVersion") == version
        ]

    def read_by_manifest_fingerprint(self, fingerprint: str) -> list[dict[str, Any]]:
        return [
            row
            for row in self._all()
            if row["evidenceManifest"]["integrityHash"] == fingerprint
        ]

    def verify(self, envelope_id: str) -> bool:
        row = self.read(envelope_id)
        claimed = row.pop("envelopeIntegrityHash", None)
        row.pop("envelopeId", None)
        return claimed == deterministic_hash(row)

    def export_analytics(self, envelope: ShadowExecutionEnvelopeV1) -> dict[str, Any]:
        from .analytics import analytics_record

        if not envelope.verify_integrity():
            raise ValueError("cannot export analytics from invalid evidence")
        return analytics_record(envelope).to_dict()

    def quarantine_record(
        self, payload: dict[str, Any], envelope_id: str, reason: str
    ) -> Path:
        target = self._safe_path(self.quarantine, envelope_id)
        record = {"reason": reason, "payload": payload}
        if not target.exists():
            target.write_text(canonical_json(record) + "\n", encoding="utf-8")
        return target

    def _all(self) -> list[dict[str, Any]]:
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.records.glob("*.json"))
        ]
