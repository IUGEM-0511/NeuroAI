# Changelog

## 1.2.0 — 2026-12-21

- EEGNet-inspired CPU temporal/depthwise spatial neural classifier and log-variance pooling.
- Unlabeled spatial alignment, source pretraining, and fixed first-run fine-tuning; 50/50 classical–neural fusion.
- Matched ninefold BNCI 2a five-state replay plus separate BNCI 2a-to-2b two-hand transfer with target T calibration.
- Local consent-gated neural transfer API and aggregate-only report/workflow. Seven additional automated tests.
- Existing v1.0 conservative virtual command path unchanged; no physical headset, medical, or transfer-gate validation.

## 1.1.0 — 2026-12-21

- Experimental CPU-only cross-person five-state classification with unlabeled covariance and spectral alignment, source ensembles and fixed one-run personalization.
- Nine matched held-participant-out transfer conditions, including reproductions of the v1.0 zero-target and one-run baselines; aggregate report and manual workflow.
- Local in-memory transfer classifier API with explicit consent, signal validation and no command outputs.
- Existing hybrid classification and conservative virtual-command path unchanged; no clinical, hardware or transfer-gate claim.
- Versioned package and Signal Lab assets, and seven added automated tests.

## 1.0.0 — 2026-12-21

- Installable Python research package with MIT license and wheel build CI.
- Versioned local SDK for explicit per-source channel metadata, units, timestamped packets, bounded packet size, rolling-rate checks, fail-closed sessions and virtual decisions.
- Default v0.8 conservative trigger policy combined with the v0.9 hybrid classification scores; optional experimental v0.9 trigger.
- CLI doctor, dashboard, local recorded replay and explicit LSL source processing.
- Packaged local Signal Lab resource, and fixed profile training-only option.
- Matched BNCI 2a E, exploratory zero-target/one-run calibration experiment, and 120 external rest-recording replays (20 additional records).
- Public aggregate report, reproduction workflow and API guide.
- No real-world actuation, medical claim, or physical headset validation.

## Earlier versions

See versioned benchmark READMEs under benchmarks/ and root README history for v0.6.0–v0.9.0.
