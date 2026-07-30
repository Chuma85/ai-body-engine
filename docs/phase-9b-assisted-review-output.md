# Phase 9B: assisted-review explanation and calibration output

`BodyEngineResultV1` now supports bounded decision-support metadata per measurement.
The metadata reports evidence sufficiency, direct/derived method, an optional bounded
uncertainty interval, coded input-quality warnings, review priority, explanation
codes, a recommendation category, explicit abstention, and model/taxonomy provenance.

Explanations, warnings, limitations, recommendations, and abstention reasons are
closed enums. The contract has no free-form explanation or recommendation field.
Abstention reasons cover insufficient image evidence, unsupported measurements,
out-of-distribution input, taxonomy mismatch, low confidence, model disagreement,
invalid body orientation, and quality-gate failure.

Confidence is marked calibrated only when a matching `CalibrationMetadata` record
identifies an approved evaluation set and its dataset version, method, date, model,
measurement-key scope, and coded known limitations. Model, measurement, or taxonomy
mismatches fail closed. Otherwise the output must state `calibrated=false` and may
carry no calibration metadata reference.

This phase adds output capability only. `OFFLINE_RESEARCH` remains the execution
default, and the Phase 7A boundary still does not execute `ASSISTED_REVIEW`.
An `ASSISTED_REVIEW` result is valid only with `canonicalEffect=false`,
`requiresHumanDecision=true`, `customerVisible=false`, and `trainingEligible=false`.
It cannot update canonical measurements, expose output to customers, authorize
training, promote a model, or deploy anything.
