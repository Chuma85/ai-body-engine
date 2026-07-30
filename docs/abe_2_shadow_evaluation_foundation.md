# ABE-2 Shadow Evaluation Foundation

ABE-2 adds a pure local comparison boundary between provider-independent normalized scan evidence and the existing `BodyEngineResultV1`. It exposes no HTTP API, performs no provider calls, does not change prediction logic, and cannot affect customer-facing values. Evaluation is explicitly restricted to `OFFLINE_RESEARCH` and `SYNTHETIC_RESEARCH`.

The evaluator normalizes safe aliases and compatible units through the ABE-1 taxonomy layer, compares canonical measurements deterministically, and emits `MATCH`, `WITHIN_TOLERANCE`, `OUTSIDE_TOLERANCE`, `MISSING_PROVIDER`, `MISSING_ENGINE`, `UNMAPPED`, `AMBIGUOUS`, or `UNKNOWN`. Ambiguous, unknown, duplicate, missing-value, and incompatible-unit inputs fail closed: rejected evidence never contributes numeric values to a comparison.

Each result records confidence on both sides, missing/extra measurements, mapping and taxonomy warnings, fixed versions, provenance, a canonical measurement manifest, a deterministic manifest hash, and a comparison fingerprint. The evaluation timestamp is an explicit input so replayed fixtures serialize identically.

Synthetic fixtures cover perfect matches, small and large deviations, missing and empty sets, ambiguous and unknown names, and unit conversion. The current dataset registry remains unchanged and training remains disabled. This foundation stores serializable evaluation output locally; it does not implement a secure remote adapter or production shadow execution.
