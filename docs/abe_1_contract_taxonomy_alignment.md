# ABE-1 Contract and Taxonomy Alignment

## Architecture boundary

AI Body Engine remains an independent evidence producer. Its versioned result is input to a future Body Intelligence Resolver alongside provider, manual-tailor, and customer-entered evidence. It does not overwrite the canonical profile, call TailorMade, or call 3DLOOK. `FutureSecureServiceAdapter` is a protocol only; ABE-1 has no remote implementation.

Runtime inference, local evaluation, candidate creation, dataset approval, training, model registration, promotion, and rollback remain separate workflows. Only inference-to-contract and local-evaluation adapters are implemented here.

## Taxonomy mapping

| Engine name | Canonical key | Finding |
| --- | --- | --- |
| `height_cm`, `weight_kg`, `chest_cm`, `waist_cm`, `abdomen_cm`, `hip_cm`, `neck_cm`, `bicep_cm`, `wrist_cm`, `inseam_cm`, `outseam_cm`, `thigh_cm`, `knee_cm`, `calf_cm`, `ankle_cm`, `bust_cm` | direct uppercase equivalent | exact semantic match / safe alias |
| `sleeve_shoulder_to_wrist_cm` | `SLEEVE_LENGTH` | explicit safe alias |
| `shoulder_width_cm` | `SHOULDER_WIDTH` | exact match |
| `shoulder_cm` | none | ambiguous: width vs length; rejected |
| `across_back_cm` | none | distinct from shoulder width/back width; rejected |
| `sleeve_cm` | none | ambiguous endpoint definition; rejected |
| `stomach_cm` | none | ambiguous abdomen vs stomach circumference; rejected |
| `trouser_length_cm` | none | ambiguous outseam vs garment length; rejected |
| `forearm_cm`, `trouser_rise_cm`, `high_bust_cm`, `bust_point_to_bust_point_cm`, `shoulder_to_bust_cm`, `waist_to_hip_cm` | none in explicit canonical v1 subset | engine-only or missing canonical definition; rejected at boundary |
| `jacket_length_cm`, `underbust_cm` | legacy canonical keys exist | mapping deferred because legacy taxonomy semantics/ranges are generic |

Canonical measurements not currently produced by the inference model include `SHOULDER_LENGTH`, `ARM_LENGTH`, `TORSO_LENGTH`, `TOP_LENGTH`, and `TROUSER_LENGTH`, plus most legacy garment/tailoring measurements. Canonical deprecated spellings such as `chest_circumference` map explicitly and retain their original key in provenance.

All contract length/circumference outputs use `CM`; weight uses `KG`. `MM`, `M`, `IN`, and `LB` are converted only where dimensionally compatible. Original key/unit belong in provenance. MakeHuman parameters and assets are not canonical measurements; the mannequin boundary exposes canonical normalized measurements and an optional opaque geometry reference.

## Data and metadata audit

The registered `gender_measurement_schema_v1` dataset previously had no explicit classification. It is now `SYNTHETIC_RESEARCH` and training-ineligible. Existing research artifacts frequently contain filesystem paths and experiment/debug fields; they must not be copied into the new result. Legacy unavailable/manual targets use `not_applicable` rather than numeric confidence; only numeric measurements may cross the new boundary, and each requires confidence plus basis.

Raw images, image bytes, local paths, credentials, secrets, tokens, unrestricted debug data, and provider-specific identifiers are prohibited. Training eligibility defaults false and becomes true only for `APPROVED_PRODUCTION_TRAINING` with an explicit approval manifest; offline research and shadow outputs can never grant it.

## Compatibility strategy

`body-engine-result/1.0.0` is immutable. Additive optional fields require a minor version and consumer tolerance; semantic or required-field changes require a new major contract and parallel adapter. Legacy Phase 4 result payloads remain unchanged. Mapping is centralized and unknown or ambiguous keys fail closed.

## Readiness

The engine is aligned for `OFFLINE_RESEARCH`: yes, for synthetic contract generation and local evaluation only. It is not ready for `SHADOW`: there is no secure service adapter, resolver integration, real-world validation, complete taxonomy mapping, production dataset authorization, or operational comparison pipeline. No production measurement-readiness claim is made.
