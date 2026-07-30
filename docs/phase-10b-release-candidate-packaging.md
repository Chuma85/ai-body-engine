# Phase 10B: release-candidate packaging

Phase 10B packages aggregate, privacy-safe model evidence for TailorMade promotion governance. It does not promote, deploy, train, register, or change an operating mode. Every generated bundle is marked `candidateOnly=true`, `operatingMode=OFFLINE_RESEARCH`, `autoPromoted=false`, `runtimeModeChanged=false`, `deployed=false`, `trainingEligible=false`, and `requiresTailorMadeApproval=true`.

The versioned release manifest binds engine, model, taxonomy and contract versions to the source commit, build, model/dependency/configuration hashes, dataset lineage, calibration evidence, measurement scope, approved inputs, limitations, aggregate and lawful subgroup metrics, failure/abstention/latency evidence, scans, reproducibility, rollback artifact, recommendation and approval references. Manifest and bundle hashes use deterministic canonical JSON.

`python -m ai_body_engine.release_candidate.cli MANIFEST --policy POLICY` validates a candidate. Optional current-manifest, artifact, fixture, and output arguments add compatibility, regression, hash, reproducibility and deterministic bundle evidence. Policies are explicit versioned inputs; the tool does not invent release thresholds.

Recommendations are advisory: `REJECTED`, `INSUFFICIENT_EVIDENCE`, `SHADOW_ONLY`, `ASSISTED_REVIEW_CANDIDATE`, `HYBRID_CANDIDATE`, or `PRIMARY_CANDIDATE`. PRIMARY is rejected when critical coverage, calibrated confidence, failure/abstention handling, sufficient evaluation, regression safety, taxonomy compatibility, or rollback evidence is absent. Passing packaging tests is not a HYBRID or PRIMARY readiness claim.
