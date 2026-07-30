# ABE-2.1 and ABE-3: offline evidence and analytics

The local research flow is:

`AI Body Scan -> normalization -> EvidenceManifestV1 -> BodyEngineRequestV1 -> offline shadow adapter -> BodyEngineResultV1 -> ShadowComparisonResult -> ShadowExecutionEnvelopeV1 -> local Evidence Store -> ShadowAnalyticsRecordV1 -> offline report`.

## Boundaries

`NormalizedScanEvidence` is the provider-independent input boundary. `EvidenceManifestV1` records reproducible source and normalized-measurement fingerprints, explicit contract versions, provenance, exclusions, warnings, and an integrity hash. Its hash excludes `createdAt` and the derived `manifestId`; this makes identical normalized inputs and versions reproducible while preserving creation time as audit metadata. Changing evidence or version metadata changes the integrity fingerprint.

`BodyEngineRequestV1` embeds normalized measurements and a minimal exact manifest reference: manifest ID, manifest fingerprint, source fingerprint, normalization version, taxonomy version, and measurement fingerprint. Validation rejects absent/unsupported or mismatched manifests, non-synthetic classification, training eligibility, and every mode except `OFFLINE_RESEARCH`.

`ShadowExecutionEnvelopeV1` keeps the manifest, request, result, comparison, lifecycle status, timestamps, warnings, failure metadata, component fingerprints, and envelope integrity hash together. Comparison failures such as unknown or ambiguous aliases, duplicate canonical mappings, missing values, and incompatible units remain visible and are never silently removed.

`LocalEvidenceStore` uses immutable, atomic local files, deterministic content-derived IDs, path-traversal checks, duplicate detection, integrity verification, and a separate quarantine. It has no database, network, Cloud Storage, or provider integration. Tests use temporary directories only.

`ShadowAnalyticsRecordV1` contains only aggregate comparison evidence, genuine confidence values, versions, fingerprints, status, duration, and warning counts. The deterministic analytics engine reports coverage, valid-value-only error metrics, confidence calibration, reliability, latency, duplicates, and safe version/provider/fixture/measurement grouping. It does not support personal or demographic grouping. JSON and Markdown reports remain local.

The versioned tolerance policy centralizes the ABE-2 comparator's existing length and mass behavior. These values are offline regression evaluation thresholds, not production fit tolerances; unknown measurements fail closed.

## Safety and limitations

This work has zero customer impact. It uses only `SYNTHETIC_RESEARCH` fixtures in `OFFLINE_RESEARCH`; training eligibility is always false. Manifests and analytics exclude names, contact details, authentication identifiers, photos, signed URLs, credentials, raw provider payloads, face data, and filesystem paths. There is no provider connection, remote service, production database, production measurement replacement, training, clinical/fit accuracy claim, or production-readiness claim. A future TailorMade adapter may consume this versioned offline request boundary only after a separate security and production authorization review.
