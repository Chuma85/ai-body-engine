# Phase 7A SHADOW execution boundary

Phase 7A adds a provider-independent, authenticated engine interface for explicitly
authorized TailorMade comparison requests. It is local code only: it is not mounted
as a FastAPI route, deployed, or reachable as a public service.

## Operating modes and authority

`OFFLINE_RESEARCH` remains the default. `OFFLINE_RESEARCH` and `SHADOW` are the only
executable modes. `ASSISTED_REVIEW`, `HYBRID`, `PRIMARY`, and `FALLBACK` fail closed.
SHADOW results are comparison-only and always set `canonicalEffect`,
`customerVisible`, and `trainingEligible` to `false`. The engine has no authority to
change TailorMade canonical measurements.

## BodyEngineResultV1

The existing `body-engine-result/1.0.0` contract is extended with `requestId`,
`executionId`, `taxonomyVersion`, `status`, privacy-safe `diagnostics`, an
`inputEvidenceSummary`, structured `failure`, and authority flags. It exposes stable
`globalConfidence` and `warnings` names while retaining legacy fields for compatibility.
Every measurement is a canonical key with value/unit, confidence, direct/derived
status, derivation basis, source provenance, warnings, evidence/review status, and
model version. Unknown and ambiguous measurement names are rejected. In particular,
shoulder width/length, sleeve/arm length, waist/waistband, outseam/trouser length,
and inseam/rise are never silently merged.

## Authorization and evidence policy

Authentication is supplied out-of-band in `CallerContext`; credentials and tokens
are not request fields. Execution requires an authenticated allow-listed caller,
the `body-engine:shadow:execute` permission, explicit SHADOW authorization and
comparison purpose, an allowed environment, a current RFC 3339 timestamp, and an
idempotency key. Same-payload retries return the original result; reuse for a changed
payload is rejected as replay.

The JSON adapter enforces an exact content type, a 32 KiB request limit, and strict
field allow lists. It rejects identity/contact/payment/flexible metadata. Evidence
is limited to exactly one front and one side item, no more than 12 MiB and 8192 px
per dimension, with JPEG/PNG or approved derived-feature media types. References
must be opaque `fixture:`, `private:`, or `derived:` identifiers. HTTP(S), public
object URLs, unsupported files, malformed dimensions, and expired private references
are rejected. Signed URLs and raw references are never persisted in result diagnostics
or audit records.

## Execution and limitations

The boundary currently uses deterministic non-personal fixture output and identifies
it as `FIXTURE`, `SYNTHETIC_RESEARCH`, and not real-world validated. It does not claim
supported accuracy or production readiness. The existing local demo inference wrapper
uses packaged synthetic predictions and is intentionally not connected until its
artifact, timeout, privacy, and taxonomy behavior is approved for this boundary.

Privacy-safe audit records contain request/execution IDs, caller classification,
mode, environment, status, model/taxonomy versions, duration, aggregate counts, and
failure category only. They contain no image bytes/references, signed URLs, credential
material, local paths, or provider response bodies. Boundary failures have stable
categories and never include stack traces or internal storage details.

## Private deployment prerequisites

Before a TailorMade adapter or remote private service is enabled, all of the following
are required: a mutually authenticated private transport; a managed caller identity
and permission mapping; a shared canonical taxonomy/version agreement; durable atomic
idempotency storage with retention; synchronized clocks; private evidence resolution
with expiry and integrity verification; malware/image decoding limits; approved model
artifact and lineage; execution timeout/circuit breaking; centralized redacted audit
storage and alerting; secret management and rotation; data retention/deletion controls;
threat modeling and security/privacy review; load and failure testing; explicit
administrator approval; and a separate TailorMade-side adapter change. No public route
may be added as part of that integration.
