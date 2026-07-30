# Phase 8B offline evaluation harness

This harness consumes only a JSON file explicitly exported and approved by a TailorMade administrator. It does not connect to TailorMade, inspect production storage, read photographs, train models, deploy services, register models, or change operating mode. Every report declares `OFFLINE_RESEARCH`, `autoPromoted=false`, and `runtimeModeChanged=false`.

## Approved import procedure

1. In TailorMade, an authorized administrator creates a privacy-safe comparison dataset under the applicable consent, purpose, retention, and evidence policies.
2. Before export, remove direct identifiers, photographs, signed URLs, provider payloads, credentials, free-form notes, and any unapproved demographic attributes.
3. Assign opaque case and subject-lineage keys. A stable subject lineage must never occur in both `TRAIN` and `EVALUATION` groups.
4. Fix the dataset, taxonomy, definition, evidence, engine, and model versions. Include SHA-256 provenance hashes and the opaque administrator-approval reference.
5. Calculate `integrityHash` as SHA-256 over canonical compact JSON with `integrityHash` omitted, prefixed by `sha256:`.
6. Transfer the approved file through the organization-approved private channel. Place it outside source control. Do not point the harness at a TailorMade database, API, bucket, or production path.
7. Run:

   ```powershell
   python -m ai_body_engine.offline_evaluation.cli approved-evaluation-manifest.json --output-dir reports/offline_evaluation
   ```

The CLI writes deterministic JSON and Markdown reports. Logs contain only dataset version, recommendation, privacy state, and `OFFLINE_RESEARCH` mode.

## Interpretation

- Verified manual and accepted canonical references produce accuracy metrics.
- Provider references produce agreement metrics, not ground-truth claims.
- Fit and alteration labels produce associations. Pattern, ease, construction, and fabric attributions are never converted into body-measurement errors.
- Acceptance recommendations are research outputs requiring administrator review. They never promote a model or runtime mode.
