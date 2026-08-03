# TailorMade / AI Body Engine idempotency boundary

This document verifies the local, disabled-by-default server boundary against the
matching caller implementation observed read-only at TailorMade commit
`2b954c79a1f48a74e97e17fcfb4dd8e1f8ed7ef8`. It does not authorize deployment,
credentials, a public route, or remote execution.

## Distinct identities

TailorMade's `BodyEngineShadowExecution.requestFingerprint` is an internal logical
execution identity. TailorMade derives it from its evidence fingerprint, selected
engine version, and `tailormade-body-engine-authorization-v1`. Its database unique
constraint is the atomic uniqueness boundary. `BodyEngineAdapterAttempt` is a child
identity, unique by `(executionId, attemptNumber)`.

AI Body Engine has two non-interchangeable request contracts. The synthetic offline
`BodyEngineRequestV1.requestFingerprint` is the SHA-256 hash of its minimized unsigned
offline request. The authenticated `ShadowExecutionRequestV1` has a client
`idempotencyKey` and an independently computed transport fingerprint. Neither hash
may be substituted for TailorMade's internal logical-execution fingerprint.

The transport fingerprint is `sha256:` followed by lowercase SHA-256 of UTF-8 JSON.
JSON uses lexicographically sorted object keys, no insignificant whitespace, ASCII
escaping, JSON booleans/null, and rejects non-finite numbers. Parsed numeric values
are normalized to integer metadata or floating-point height/confidence values.
Requested measurements are canonicalized, deduplicated, and sorted. Evidence is
sorted by role then opaque reference. Missing optional `heightCm` and `bodyCategory`
normalize to JSON null; evidence expiry normalizes to UTC RFC 3339 or null. Empty
measurement lists remain empty and are distinct from null.

Included fields are transport schema, engine/model and authorization-policy versions,
authenticated caller/tenant/account scope, operating mode, opaque scan reference,
normalized evidence version, taxonomy, authorization classification, purpose,
environment, optional height/body category, canonical requested measurements, and
approved evidence metadata including opaque reference. The delivery request ID,
request timestamp, client idempotency key, credentials, tokens, nonces, raw image
bytes, and other volatile metadata are excluded. Credentials are out-of-band and are
validated before lookup. The fingerprint itself reveals no source fields.

## Replay, retry, and retention

The durable database store scopes a client key by authenticated caller, tenant, and account.
A matching replay returns the committed result. A changed semantic payload, evidence
identity, or evidence version under that scoped key returns `409 REPLAYED_REQUEST`.
Different authorized scopes cannot retrieve or infer one another's entry. Creation,
execution, and result publication are serialized atomically in the local boundary, so
concurrent duplicates produce one logical execution and one first attempt; an in-flight
replay returns stable pending correlation instead of starting duplicate work.

Deterministic failures are retained and replayed. A retryable (`5xx`) boundary failure
retains the same execution and creates the next explicit processing attempt. A caller
that times out must retry/lookup with the same scoped key; it must not invent another
execution. Records are retained for 86,400 seconds, exceeding the declared 3,600-second
maximum retry window. Cleanup is lazy and transactionally performed on scoped access;
the maintenance boundary remains disabled. After expiry the key is treated as a new
request and receives a new execution ID. SQLite provides disposable local validation
and the additive PostgreSQL DDL defines the production-family schema without applying it.

## Compatibility map

| Field | Owner / producer -> consumer | Format and uniqueness | Mutable / network | Sensitivity |
|---|---|---|---|---|
| Internal `requestFingerprint` | TailorMade shadow service -> Prisma | lowercase SHA-256; globally unique logical execution | immutable; no | derived from opaque evidence identity/version, engine and policy |
| Transport fingerprint | AI Body Engine boundary -> local idempotency store | `sha256:<64 hex>`; unique within authorized scope/key | immutable; not supplied over network | privacy-safe derivation |
| Client `idempotencyKey` | TailorMade transport caller -> AI Body Engine | opaque safe ID; unique within caller/tenant/account | immutable per delivery series; yes | no secret allowed |
| Caller/tenant/account | authenticated adapter -> authorization and store | three opaque safe IDs | immutable for lookup; out-of-band | indirect isolation identifiers; never hashed alone or logged here |
| Evidence identity/version | TailorMade caller -> canonical transport payload | opaque scan/reference plus required normalized version | immutable per logical input; yes | indirect; no raw evidence |
| Authorization-policy version | each repository | versioned constant | immutable; TailorMade internal value does not cross | none |
| Engine/model version | each repository/adapter -> execution/result | version strings | immutable per execution; result crosses | none |
| Execution/request ID | AI Body Engine service -> result/audit | random opaque `exec:`; caller request ID echoed for correlation | immutable; yes | no direct sensitive data |
| Attempt number | AI Body Engine local store / TailorMade adapter attempts | positive integer under execution | append-only; not in result | none |
| Result correlation | AI Body Engine result -> TailorMade adapter | `requestId`, `executionId`, `runId`, input reference, versions | immutable; yes | opaque references only |

TailorMade commit `2b954c7...` implements matching caller verification, canonical
fingerprinting, durable scoped claims, retry attempts, and loopback-only HTTP controls.
The server implementation is ready for TailorMade compatibility work, but paired local
verification remains blocked until TailorMade pins this regenerated artifact and aligns
its wire request/result validation. End-to-end or remote readiness is **not** cleared:
no endpoint, credential, identity provider, deployment, or production configuration
exists, and all restricted operating modes remain disabled.
