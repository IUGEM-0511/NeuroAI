# NeuroAI v2.8 developer guide

Research only. Non-invasive 250 Hz EEG with an explicit 17-electrode montage. Virtual commands are not physical control signals, medical decisions, or calibrated probabilities. No profile is inferred automatically. Obtain authority to process each recording or live source; do not upload EEG or individual model parameters.

## Install

Python 3.12 tested; core project installs under Python 3.11–3.13 (other versions not tested).
From the repository root:

```sh
python -m pip install .
neuroai-research doctor
# For hybrid inference and local Signal Lab:
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[benchmark,lsl]"
neuroai-research dashboard
```

Open http://127.0.0.1:8765/ on the same machine. The dashboard's default generates synthetic signals; it does not simulate validated decoding performance. Core package is not currently published to PyPI. Generate a wheel with `python -m build --wheel`; the CI package workflow provides an artifact.

## Train authorized local profiles

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.hybrid_benchmark --train-only --workers 3 --torch-threads 3
```

Creates v0.8 classical JSON and v0.9 hybrid config plus weight-only Torch state dict under excluded local reports directories. The training-only mode does not score E or external rest recordings. The files are not included in the installed package. Match the specific participant's profile to input. No generic zero-calibration command profile is shipped; the exploratory transfer experiment is classification-only.

## SDK

```python
import numpy as np
from neuroai.api import InputSpec, ResearchSession
from neuroai.command_data import CHANNELS, RATE

# Exact channel labels, declared units, sample rows, timestamps in seconds.
spec = InputSpec(CHANNELS, ("uV",)*17, RATE)
with ResearchSession.from_profiles(
    "reports/v0.8.0/local_profiles.json",
    "reports/v0.9.0", profile_id=1, spec=spec, consent=True
) as session:
    # Synthetic example only. A real caller supplies fresh ordered data.
    samples = np.random.default_rng(1).normal(size=(500, 17))
    timestamps = np.arange(500) / RATE
    for result in session.push(samples, timestamps):
        print(result.virtual_command, result.signal_valid)
```

`Decision` has end_sample, elapsed_seconds, virtual_command (None if no command), scores (five floats or None), signal_valid, processing_ms. Scores are ordered idle, left, right, feet, tongue. Scores and gate decisions need not agree because the conservative gate uses the classical intent head and the display uses hybrid classification.

InputSpec accepts reordered required electrodes and explicit supported units (uV/mV/V; see UNIT_SCALE). Extra channels may be provided but are not used for decoding. No implicit rate conversion, channel guessing, or identity inference. ResearchSession limits packet size, checks finite samples and strictly increasing timestamps, rolling sample rate across small packets, and gap detection. If a packet is malformed the session closes; it must not silently restart. The input decoder also applies a fixed signal-quality screen, causal confidence smoothing, cooldown and release-to-rearm. A closed session cannot accept further data. The default is the conservative v0.8 gate; `experimental=True` explicitly selects v0.9 gate.

## Recorded replay and optional LSL

```sh
neuroai-research replay data/bnci2a/A01E.mat --profile 1 --consent --seconds 30
neuroai-research lsl "exact-source-id" --profile 1 --consent --seconds 30
```

The CLI returns aggregate-only counts; use --experimental-gate to opt into the previously tested experimental setting. The exact LSL source ID must be explicitly supplied; no automatic selection. LSL requires 250 Hz and declared units/channel labels. The arrival watchdog expires after a second without fresh chunks, and timestamp discontinuity/clock-reset errors stop the reader. Hardware support is only protocol-level; physical headsets have not been validated. Synthetic same-host loopback:

```sh
python -m neuroai.sdk_loopback
```

Real replay in local browser:

```sh
python -m neuroai.dashboard --replay data/bnci2a/A01E.mat --profile 1 --consent-replay
```

To opt into the v0.9 experimental command gate, add --experimental-gate. The old --preserve-v08-gate parameter is retained for compatibility. The server is local loopback only, rejects non-local Host and Origin, and serves a fixed resource and small action endpoint.

## Development

```sh
python -m unittest discover -s tests -v
python -m build --wheel
```

Benchmark dependencies were pinned in requirements-benchmark.txt; CPU torch 2.8.0 tested. Report raw-data exclusions and all tradeoffs, including failures. Do not commit data, reports, weights, participant traces or private profiles. MIT covers original project code and docs, not the separate dataset or third-party rights.

## v1.1 experimental cross-person classifier

The new CPU-only path is deliberately separate from ResearchSession and virtual
command policies. For authorized local recordings, use the exact 17-channel montage,
250 Hz and microvolts, 375-sample windows. Provide a separate reference recording
(at least 30 quality-valid windows) from each source and the target.
Source labels must cover the five classes; no target evaluation data may enter fitting.

```python
from neuroai.transfer_model import (
    windows_to_features, fit_aligned_ensemble, TransferClassifier,
)

# Collect locally with authority to process each participant's EEG.
# Each source tuple contains (labeled_windows, labels, reference_windows).
# Reference windows need no labels.
source_model = fit_aligned_ensemble([
    (windows_to_features(w), y, windows_to_features(ref))
    for w, y, ref in authorized_source_recordings
])
decoder = TransferClassifier.calibrate(
    source_model, target_reference_windows, consent=True,
    # Optional, both from the target calibration session:
    # labeled_windows=target_labeled_windows, labels=target_labels,
)
scores = decoder.predict(fresh_target_windows)  # N x 5
```

The optional personal model is blended 50/50 with the aligned source ensemble.
Use fit_aligned_pool for the pooled alternative.
These are experimental scores, not calibrated probabilities or commands. The API
rejects invalid signal windows instead of emitting a prediction. Never adapt the
reference on evaluation or future data during a benchmark. Source models and
reference parameters stay in memory; no automatic serialization or upload.
The caller must enforce distinct source identities and a disjoint target evaluation
session. No pretrained transfer profile is distributed.

## v1.2 experimental neural transfer

The optional CPU Torch branch uses learned temporal filters, depthwise spatial
filters and log-variance pooling. It is EEGNet-inspired, not an exact EEGNet
implementation. It uses the same 17-channel 250 Hz montage and 375-sample
microvolt windows as the classical transfer API. All processing is local.
Use recordings that you are authorized to process, and maintain distinct source
participants, target calibration and target evaluation sessions.

```python
from neuroai.neural_transfer import fit_source_model, NeuralTransferClassifier

# Each source tuple is (labeled_windows, labels, unlabeled_reference_windows).
# All five labels must be represented in the source training data.
source_model = fit_source_model(authorized_source_recordings, consent=True)
decoder = NeuralTransferClassifier.calibrate(
    source_model, target_reference_windows, consent=True,
    # Optional first-run labeled personalization:
    # labeled_windows=target_labeled_windows, labels=target_labels,
)
scores = decoder.predict(fresh_target_windows)
```

For the fixed fusion experiment, independently train the v1.1 aligned pooled
classifier (unlabeled calibration) or aligned source ensemble plus personal
classifier (labeled calibration) on the same permitted data. For corresponding
fresh windows, average its five scores with the neural scores:

```python
combined = 0.5 * classical_decoder.predict(fresh_target_windows) + 0.5 * scores
```

No pretrained profile is bundled. The API has no command outputs, and its scores
are not calibrated probabilities. Target reference needs at least 30 signal-valid
windows; it must not contain evaluation windows. All labels, fitted parameters,
and source recordings stay local. The 3-channel binary cross-dataset experiment
is a separate research benchmark, not a supported real-time command mode.

## v1.3 sample-efficient transfer

CPU-only optional Torch self-supervised masked **descriptor** reconstruction:
frequency-band covariance tangent vectors and power descriptors, not raw EEG
waveform reconstruction. The source encoder learns from signal-valid source
windows without class labels; a class-balanced, source-scaled logistic head
then learns supervised classification. Optional target labels receive a fixed
25% total training weight. Reference fit and model training never use evaluation
recordings. Keep recordings local and obtain processing authority.

```python
from neuroai.sample_efficient import SampleEfficientClassifier

# Each authorized source tuple:
# (labeled_windows, labels, reference_windows, unlabeled_training_windows).
# Distinct people, exactly 17 channels in CHANNELS order, 250 Hz, 375 samples,
# microvolts. Drop invalid windows before passing them to the model.
decoder = SampleEfficientClassifier.fit(
    authorized_source_recordings, target_reference_windows,
    # Optional supervised calibration; both or neither:
    # target_labeled=target_labeled_windows, target_labels=target_labels,
    consent=True,
)
scores = decoder.predict(fresh_target_windows)  # N x 5
```

For controlled trial-budget experiments use `valid_budget(y, trial_ids, 2, 5)`
or `valid_budget(y, trial_ids, 4, 5)` only on the target's labeled calibration
session, never on E data. This selects the earliest eligible complete trials of
each motor-imagery class and their own idle windows. The model can also use all
first-run target labels. Reference recordings need at least 30 valid windows.
No source EEG, labels or feature vectors are retained as model fields. Learned
model parameters may still be sensitive; do not publish individual profiles.
This remains a classification-only research API, not a command or clinical model.

## v1.4 robust transfer and abstention

The CPU optional Torch experiment uses five frequency-band covariance/power
tokens, a compact Transformer, and classical expert scores. Source experts
are weighted according to target calibration performance with shrinkage toward
equal weights. Ten predeclared candidates are compared in **two trial-grouped
out-of-fold splits of the labeled target first T run**. Temperature and score
threshold also come from these calibration-only predictions. The full first-run
model is refitted after selection; temperature/threshold may not remain perfectly
calibrated after refitting or distribution shift. No E data is used.

```python
from neuroai.robust_transfer import RobustTransferClassifier

# Each authorized source is (labeled_windows, labels, reference_windows).
# 17 CHANNELS-ordered electrodes, 250 Hz, 375 samples, microvolts.
# Target trial IDs are actual trial identifiers, not window indices.
decoder = RobustTransferClassifier.fit(
    authorized_source_recordings,
    target_reference_windows,
    target_labeled_windows,
    target_labels,
    target_trial_ids,
    consent=True,
)
scores, states, accepted = decoder.predict(fresh_target_windows)
# states = -1 for a rejected window; 0..4 for a predicted state.
```

The API also requires the separate raw signal-shift guard to accept a window. This guard was added after the confidence-only noise stress revealed overconfident errors; its standalone diagnostic uses only first-run reference thresholds. The combined guarded classification accuracy has not been benchmarked end-to-end. A rejected window is not a command, nor is an accepted prediction a command.
The API does not drive devices and rejects malformed or poor-quality inputs.
Maintain a separate evaluation session, and never treat a high score as
certainty about a person's thoughts or intentions. The existing conservative
virtual-command policy is unchanged. No physical headset or clinical validation.
The stress benchmark uses fixed synthetic 10 µV additive noise and historical
PhysioNet resting EEG; it is not an experiment measuring emotional state.

## v1.5 noise-aware transfer and external-background abstention

The CPU experiment trains on a clean labeled T window and one copy with a
random 3–18 µV Gaussian white-noise SD, then fits a class-balanced direct
classifier. A separate two-state task-activity proxy is exposed to task idle
windows and external resting EEG. The negative background weights are split
between source task-idle and external rest. Target training labels receive 25%
of total training weight. Two trial-disjoint folds of the target first T run
and a separate external-rest validation group set thresholds before E scoring.

```python
from neuroai.noise_aware import NoiseAwareTransferClassifier

# Each source tuple:
# (labeled_windows, labels, calibration_reference_windows).
# Target trial IDs must identify actual trials rather than window indices.
# External rest train and validation must be from distinct people and separate
# from the intended held-out rest test group.
decoder = NoiseAwareTransferClassifier.fit(
    authorized_source_recordings,
    target_reference_windows,
    target_labeled_windows,
    target_labels,
    target_trial_ids,
    external_rest_train_windows,
    external_rest_validation_windows,
    consent=True,
)
scores, states, accepted = decoder.predict(fresh_target_windows)
# -1 = abstain; 0..4 = classification-only state
```

All windows are 17 CHANNELS-ordered electrodes, 250 Hz, 375 samples, microvolts.
The joint prediction requires signal-shift guard and classifier confidence; an
active state also requires the activity proxy threshold. An idle prediction
does not require an activity threshold. This is not a reliable intent detector:
the external recordings have no verified moment-to-moment intention labels,
and dataset/device differences may be learned instead of task activity.
No physical actuation, virtual-command integration, clinical validation, or
guarantee against false classifications. Malformed or poor-quality inputs fail
closed. The previous conservative command policy remains untouched.

## v1.6 algorithm comparison primitives

`neuroai.algorithm_lab` is a CPU-friendly, experimental classification-only
module. Its components require the established 17-channel, 375-sample window
format (microvolts), aligned five-band covariance-log/power descriptors and
explicit caller authority to process recordings. They neither read live
hardware nor issue virtual or physical commands.

- `adaptive_filter(windows)`: bounded spectral subtraction using 45–100 Hz
  per-window noise estimates. Must be followed by the usual descriptor
  extraction and a reference fitted to filtered calibration windows.
- `fit_paired_denoiser(clean, noisy)`: source-only masked reduced-rank
  reconstruction from paired aligned descriptors. No labels. The returned
  encoder's `features(z)` concatenates standardized original features and
  a predicted clean latent. Fit it before splitting target calibration,
  using ONLY other people's source training data.
- `fit_riemannian(sx, sy, tx, ty)`: five-band log-Euclidean SPD centroids
  in whitened covariance-log coordinates. The model's `predict(z)` returns
  five-state scores (not necessarily calibrated probabilities).
- `fit_linear_transfer(..., personal=True)`: target-only classification
  with source-fitted feature scaling. `choose_personal_weight` selects a
  convex blend with the pooled model using held-out T trials.
- `causal_scores(p, valid)`: causal exponential moving average over
  completed-window scores. Pass the full chronological quality mask, not
  a label-filtered sequence; call separately for each recording. Gaps
  reset the state. The completed 1.5 s window and 0.5 s stride still
  impose acquisition latency; smoothing may increase response latency.
- `choose_policy`: per-candidate threshold selection using trial-disjoint T
  calibration and distinct resting validation data. `joint_decisions`
  emits state IDs or -1 for abstention; no actual trigger events.
- `compose_scores`: equal blend of the learned-feature, geometric,
  personalized and adaptive-filter branches followed by causal smoothing.

Use `python -m neuroai.algorithm_benchmark --preloaded` for the complete
ninefold experimental comparison instead of fitting on E data. The existing
conservative command pipeline is unchanged. Background labels and synthetic
noise do not validate real intentions, emotion, or real-world device safety.

## v1.7 causal temporal Transformer and adaptive rejection

The experimental `neuroai.temporal_transformer` module consumes the existing
aligned covariance-log/spectral descriptors, plus a full recording-level
quality-valid timeline. It does not connect to hardware or issue commands.
Use caller-authorized recordings only.

- `context_indices(valid)` constructs four completed-window indices in
  causal order. Invalid windows and recording boundaries reset history.
  `gather_context(z, indices)` adds an explicit presence bit for padding.
- `fit_source_transformer(streams, seed=..., epochs=10)` trains a compact
  two-layer, four-head attention network with source-only standardization.
  Each source stream is a dictionary with aligned `z` (valid rows),
  full-length boolean `ok`, and full-length `truth` (-1 for unlabeled).
  Label selection affects the loss, not the chronological context. It returns
  a frozen encoder plus labeled source features/labels/raw descriptors for
  downstream heads. Never include the held-out target evaluation recording.
- `encoder_features(encoder, z, valid)` returns neural five-state scores and
  embeddings with a residual current-window spectral descriptor.
- `fit_personal_heads(sx, sy, tx, ty)` fits a 75/25 pooled transfer head
  and target-only head on frozen features. `choose_personal_weight` selects
  a blend on **trial-disjoint calibration OOF** scores. Fit the temperatures
  and rejection thresholds on calibration only, then freeze.
- `shift_strata(diagnostics, upper)` returns 0 (reference range), 1 (shift)
  or -1 (gross shift). `choose_adaptive_policy` learns separate conservative
  confidence/activity thresholds from target T calibration and separate
  resting validation data. Sparse strata fail closed, and gross shift
  always abstains. `adaptive_decisions` returns state IDs or -1, not actions.
  Numerical strata, activity probabilities, and acceptance are NOT verified
  intent, artifact type, or safety indicators.

Run `python -m neuroai.temporal_benchmark --preloaded --workers 3` with the
specified public datasets and the frozen v1.6 aggregate file. See
`benchmarks/v1.7.0/README.md` for details. Four windows cover up to 3 seconds
of preceding/current sampled EEG (1.5 s windows, 0.5 s stride); decisions
use completed windows only. No end-to-end response latency has been measured.
No modifications to the prior conservative virtual-command mode.

**Observed limit:** v1.7 adaptive E idle-as-active reached 54.34% at 10 µV; this path is experimental and must not be promoted into a command policy. Keep v1.6 as the conservative reference.

## v1.8 independent activity proxy and dual-stage temporal decoding

`neuroai.dual_stage` contains classification research primitives, not a
verified intent detector or command controller. Use authorized recordings
and the existing 17-channel aligned descriptors and full valid timeline.

- `activity_features(z, valid)` adds causal spectral mean and current-minus-
  history change features to the aligned current-window descriptor. Invalid
  windows reset history. `fit_activity(sx, sy, tx, ty, rest)` fits a separate
  binary detector from labeled T task windows (0 idle proxy / 1–4 imagery)
  and distinct training-rest background. Source-only scaling; 50/40/10%
  source/target/rest weight. No motor-class confidence is used as the
  activity score.
- `fit_motor_encoder(streams, seed=..., epochs=10)` trains a four-class
  causal Transformer (same temporal architecture as v1.7) only on
  labeled source motor windows, while allowing unlabeled past windows
  as context. It returns the frozen encoder and active supervised
  embeddings/labels. `motor_features` adds the spectral residual;
  `fit_motor_heads` trains 75/25 pooled and target-only four-class heads.
  Choose blend and temperature on trial-disjoint T OOF active scores.
- `forced_states(a, q)` uses activity score >=0.5 to classify as one
  of the four motor classes and otherwise returns 0; no abstention.
- `choose_dual_policy(streams, dwells=(1,))` learns activity threshold,
  motor-class confidence, nonnegative shift margin, and requested
  dwell choices. Supply calibration-only full timelines with fields
  `a`, `q` (four-class score), `strata`, `ok`, `truth`, `group`; the
  four groups are clean T (0), 10 µV T (1), eyes-open validation-rest (2)
  and eyes-closed validation-rest (3). Calibration constrains worst
  supported idle and rest groups (5% and 0.5% respectively); no feasible
  policy -> abstain. Sparse shifted strata disable shifted acceptance.
  No guarantee these budgets transfer to independent evaluation.
- `decode_timeline(a,q,strata,valid,policy)` applies the independent
  activity/class checks, rejects gross shift, then confirms the same
  active class on consecutive windows. Call separately per recording.
  A gap, change of class, idle decision or rejection resets active
  confirmation. Outputs are window-level state IDs or -1 (abstain);
  not physical or virtual commands.

See `benchmarks/v1.8.0/README.md` and run
`python -m neuroai.dual_stage_benchmark --preloaded --workers 3` for the
ninefold historical comparison. The prior virtual-command path is unchanged.

## v1.9 robust activity research API

`neuroai.robust_activity.floor_spectral(windows)` estimates a flat spectral
noise floor per CAR channel from 65–100 Hz and subtracts no more than 75% of
band energy; it is a heuristic, not a measured noise/artifact detector.
Fit `RobustReference.fit(spectral, diag)` only on the unlabeled clean
calibration reference. `robust_features(z, spectral, valid, ref)` consumes
aligned multiband tangent vectors and corrected spectral features in full
chronological valid-window order; causal context resets on invalid windows.
Call separately per recording. `fit_consistent(..., pair_clean, pair_noisy,
penalty=4)` uses paired **source-only** perturbation directions to regularize
the binary log-odds. Set penalty=0 for the matched feature ablation.
`dynamic_decisions(a, q, strata, severity, valid, policy)` returns five-state
window classifications or -1; not commands. Severity is a bounded continuous
deviation from a fixed calibration signal distribution, not a verified
artifact class or emotion estimate. `choose_dynamic` fits the threshold,
confidence, severity slope and 1/2-window same-class confirmation from
grouped T out-of-fold scores and separate validation-rest recordings.
Threshold never decreases as severity increases, gross shift abstains,
sparse shifted groups are disabled, and no feasible calibration policy
disables acceptance. Actual test risk is not guaranteed by calibration.
See [v1.9 benchmark](../benchmarks/v1.9.0/README.md) for full data protocol.
No change to the existing virtual-command pipeline.

## v2.0 multi-expert quality-aware research API

`neuroai.expert_fusion.FilterBankCSP.fit(cov, y)` fits five-band
generalized-eigenvector filters on source-only aligned covariances and
cue labels (binary idle/active and four active one-vs-rest contrasts).
`transform(cov)` returns log trace-normalized spatial variances.
The geometry expert uses existing aligned Riemannian tangent coordinates;
`fit_tcn(streams, epochs=8)` trains a causal temporal convolutional
encoder with independent binary activity and four-class active-only
losses, freezing its features for separate personal heads. Inference
history resets at invalid windows/recording boundaries; all inputs are
completed windows, not future samples or explicit cue timing.
`fit_quality_weights(a, q, severity, y, group, dynamic=...)` accepts
T-trial-held-out probabilities plus distinct validation-rest predictions
only: three activity values and three four-class motor score vectors per
valid window, continuous [0,1] reference-deviation severity, task groups
0/1/2 and rest groups 3/4 (rest label -1). It fits separate regularized
simplex mixtures for activity and motor; minimum expert weight .05.
A quality-aware mixture interpolates low/high severity endpoints and
falls back to matched global weights if calibration support is sparse.
`QualityWeights.fuse` returns two fused scores and both per-window weight
vectors. It does not learn weights from evaluation data, identify emotions,
or guarantee risk. Classification and rejection use the v1.9 dynamic
policy; no change to the existing virtual-command pipeline. See the
[v2.0 benchmark](../benchmarks/v2.0.0/README.md).


## v2.1 risk-constrained expert fusion (offline research)

Run the chronological nine-person benchmark:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.risk_fusion_benchmark --workers 3
python -m neuroai.risk_fusion_report
```
Use `--preloaded` only when all BNCI2a and PhysioNet rest files are already cached. Source experts are frozen; personal heads use labeled target T runs 1 or 1–3. T run 4 calibrates mixture and four-class scores; run 5 selects a fusion and gate under empirical risk budgets; run 6 independently audits and can veto active output. Rest subjects are disjoint by stage. No audit or E tuning. Compare the one-run, three-run quality-only, three-run joint risk, and tighter-budget policies. The pre-audit diagnostic is not a deployment candidate.

`neuroai.risk_fusion.expert_evidence` computes activity votes, motor consensus and score margin. `choose_risk_policy` requires complete chronological task and rest records with disjoint selection labels; `audit_policy` must receive independent records. `risk_decisions` returns classification labels -1 (abstain), 0 (idle), 1–4 (cued motor class); missing/failed audit cannot produce active output. Invalid timeline windows reset same-class confirmation. No automatic unsupervised self-training or hardware integration. These empirical budgets are not formal risk bounds, and the SDK's existing virtual-command behavior remains unchanged. See [benchmark protocol](../benchmarks/v2.1.0/README.md).


## v2.2 class-conditional tiered risk (offline research)

`neuroai.tiered_risk.select_tiers` uses independent gate-selection records to choose each emitted movement class's primary fusion and thresholds. Two fixed, nested tighter alternatives are derived before the audit. `audit_tiers` evaluates the family on separate held-out records and selects the first passing tier per class, or disables that class. The same audit records are used for all tiers, so this is empirical selection, not a statistical guarantee. `decisions` accepts synchronized expert-fusion records and returns labels 1–4 or -1 (abstention), plus conflicting-window count; no explicit idle label. Missing/failed audit is a veto. Conflicting positive classes abstain. No threshold change on E, no substitution of a runner-up, no physical command integration.

The four emitted classes receive equal shares of full empirical idle-window, idle-trial, rest-recording, wrong-direction-window and wrong-direction-trial budgets. Direction risk is checked per other true movement class, condition, and supported shift strata. Selection uses 80% of each allocation; audit checks the allocation itself. `direction_metrics` reports exact wrong positive labels, correct positive labels, and missing/idle classifications. See [benchmark protocol](../benchmarks/v2.2.0/README.md). The existing research/virtual SDK is unchanged.


## v2.3 adaptive allocation and causal evidence (offline research)

`neuroai.adaptive_evidence.select_policies` searches five prespecified variants with shared source/personal heads: matched v2.2, adaptive budget only, temporal evidence only, combined, and half-budget combined. The full 16-unit joint budget is split among classes in two-unit steps (minimum 2 and maximum 10 units per class); half-budget uses eight units and one-unit steps. The same class share applies to each empirical risk type. Allocation and one-to-three-window history are learned on T5 only. A one-window view is identical to v2.2; longer views use quality-weighted trailing average on a contiguous, same non-gross stratum history, with unsupported histories prohibited from emitting. Current motor votes are retained only if the pooled winner matches the current winner; current activity votes are not fabricated. All decisions use completed windows only.

`audit_policies` checks the already frozen tiers on T6, selects first passing tier or off, and never reallocates risk after audit. `decisions` returns labels 1–4 or -1 and conflict counts for each variant, rejects gross shift and conflicts, and requires synchronized chronology. There is no online risk reallocation, hidden adaptation on E, or physical command integration. The empirical budget and same-audit tier choice do not establish a statistical risk bound. See [protocol](../benchmarks/v2.3.0/README.md).

## v2.4 category-protected and verified recovery (offline research)

`neuroai.protected_evidence.select_recovery(records, baseline)` takes
synchronized T5 records for three distinct experts (`geometry`, `fbcsp`,
`tcn`) plus three existing fusions (`equal`, `fixed`, `quality`), and
the gate-frozen v2.2 uniform baseline tier family. Proposals for each
emitted class must have zero observed candidate positives on *all* valid
labeled negatives (idle and each other true class) and external rest,
regardless of baseline output. Search ranks worst-condition incremental
recall vs the primary baseline on T5, then mean, then total correct
support. The three recovery families are risk-only, held-out expert and
separated spatial evidence. In the latter two a verifier does not
participate in its proposal; this is structural separation, not
statistical independence. The separated variant uses geometry and FBCSP
and a verifier lag of history + 2 strides (0.5 s each) to exclude sample
overlap with the current pooled 1.5-s proposal windows; preceding dwell
checks can overlap, and temporal correlation remains. No future samples,
labels, gaps, or gross/quality transitions are bridged by verification.

`audit_recovery(policies, records)` requires independent T6 records.
It checks the three frozen nested tiers, each with zero negative
candidate windows, supported shift and at least one correct labeled
candidate; first pass or off. Audit does not refit or adjust thresholds.
`decisions(records, baseline, recovery)` returns research labels 1–4 or
-1 and conflict counts. The audited v2.2 label is immutable; its conflicts
continue to abstain; only unoccupied windows can be recovered; conflicting
recovery labels abstain. Missing/failed approval never emits.
The fresh v2.3 uniform temporal-only comparator stays separate.
Unlabeled task intervals are not counted as known negatives. Zero
observed incremental error in finite calibration/audit samples does
not establish a prospective zero-error guarantee. The same T/E
cohort is reused; no new hardware or SDK virtual command path.
See [protocol](../benchmarks/v2.4.0/README.md).

## v2.5 independent candidate correctness scoring and category-level net gain (offline research)

`neuroai.trust_gain.fit_detector(records)` accepts chronological pairs of
raw frozen-head predictions (`a`, `p`, `l` of shapes valid×3,
valid×3×4, valid×3×4) and labeled quality records exclusively from T4 and
mixture-rest; personal heads were fit on T1–3. The detector does not use
the T4-fitted fusion/motor temperature, nor T5/T6/E labels. Fit separate
L2-regularized balanced logistic models for the four candidate classes
on raw expert activity, class probability, rival margins, joint scores,
severity and trailing causal evidence from the previous two complete
windows. Retain one row every three full-window strides in training,
not a claim of independent trials. Sparse classes have no fitted model.
`trust_scores(detector, raw, record)` returns full-chronology candidate
scores and raw expert support counts; balanced scores are confidence
rankings, not calibrated probabilities of correct intent. No future
samples. History resets on invalid/gross/stratum and record boundaries.

`reference(p, base, rescue, audited)` reproduces v2.4 separated
spatial/time evidence decisions and original occupied/conflict mask.
`select_policies(p, base, occupied, score, support)` compares veto-only,
additive rescue and joint net-gain policies on T5 primary reference
outputs, using three frozen gate-ranked distinct masks per class at most.
Each policy checks exact wrong output counts for every true/emitted
pair, condition and quality stratum; no new wrong trial identities for
each exact pair (idle and active states may share a trial), no higher
rest counts in any recording/stratum, and nonnegative correct gains
per condition. Rank worst-condition gain, total gain, reduced errors and
fewer altered labels. `audit_policies` checks unchanged candidates against
the actual approved v2.4 reference on independent T6, first passing or
unchanged; no search after T5. `decisions` may suppress a reference
positive but cannot relabel it or resolve conflicts. Only originally
unoccupied windows can be rescued; only the detector's top candidate
with sufficient expert support and supported stratum is eligible.

Same data cohort and overlapping windows, same audit evaluates a finite
family; zero observed incremental risk on T5/T6 does not establish
prospective safety, especially under drift. No physical or existing
virtual command integration. See [protocol](../benchmarks/v2.5.0/README.md).

## v2.6 grouped cross-fitted error detection and risk/coverage stability (offline research)

`neuroai.crossfit_trust.donor_pairs(subject)` identifies two reciprocal
source/donor groups of three BCI IV 2a participants, excluding the target's
entire three-person group. Source encoders use only their own group; a
donor's personal heads use that donor's T1–3 and source features, and the
detector consumes that donor's T4–6 raw head scores. Thus six other
participants per outer target contribute out-of-sample detector examples;
the target group is absent from both crossfit encoder training and donor
head training/scoring. Group-source models are deliberately smaller than
the eight-person outer model; transfer mismatch is possible.

`training_rows(records)` extracts causal raw expert features, labels and
expert support, taking one of every three full timeline windows. Additional
real rest S050–059 (20 EDFs, eyes open/closed), disjoint from all previous
rest splits, contributes detector-only negative examples; not used by
outer or inner expert heads, gate, audit or test. Rest is a background
proxy, not verified absence of intention. `fit_crossfit(donor1, donor2,
local, extra)` fits pooled class-specific regularized logistic models
with fixed block weights .35/.35/.20/.10 and two separate group models.
Right-hand specialist balances each negative true state within each
block and triples weight for negatives with at least one active agreeing
expert (normalized within negative state). Scores are rankings, not
calibrated probabilities. `trust_views` returns pooled, right-specific
guarded and all-class stable score/support/eligibility views. Right-hand
score can only be lowered by specialist; right-hand rescue requires
two-group winner agreement, same previous completed winner and quality
stratum, two active agreeing experts, and margin ≥.05. Stable rescues
extend group/previous-window and two-expert checks to all classes.

`select_policies` uses T5 only, fixed thresholds plus T5 eligible-score
quantiles, up to three frozen gate-ranked candidates per class. Existing
v2.5 exact wrong-pair/condition/quality, wrong trial identity, rest and
correct-gain constraints remain. Right guard for right outputs and
stable all classes additionally require positive net correct gain in at
least two conditions and new correct windows in at least two distinct
trials in one condition. T6 first passing fixed candidate or reference;
no relabel or conflict resolution. `coverage_curve` descriptively
evaluates fixed trust cutoffs on reference-positive E outputs, reports
coverage/error fractions and worst subject risk among folds with ≥5
retained outputs. No E threshold selection. No SDK/device path change.
See [protocol](../benchmarks/v2.6.0/README.md).

## v2.7 offline cross-dataset hand transfer and risk analysis

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.transfer_risk_benchmark --workers 3
```

This downloads the public PhysioNet EEGMMIDB unilateral imagery sessions R04/R08/R12 for 36 people and the existing BNCI/rest references if needed. To reuse verified local files pass `--preloaded`. It produces aggregate JSON and a source/size/SHA-256 manifest in the ignored `reports/v2.7.0/` directory. See [protocol](../benchmarks/v2.7.0/README.md). No saved per-person scores, EEG or weights are uploaded. Fit/class-specific score, audit and additive-only utilities are in `neuroai.transfer_risk`; they are research functions, not a live SDK or physical command profile. The statistical source screen uses independent subject any-event indicators and a multiplicity-corrected one-sided Clopper-Pearson bound; it is not a guarantee of risk under distribution shift.

## v2.8 genuinely new external motor imagery evaluation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.fresh_cohort_benchmark --workers 4
python -m neuroai.fresh_cohort_report
```

Downloads the original source EEG (if missing), including 13 disjoint new PhysioNet people and eight AlexMI (NEMAR pinned original FIF source) people. Use `--preloaded` for verified local data. Refit and exactly verify the v2.7 standalone hand-head historical scores; assess those heads on new PhysioNet participants. Separately evaluate portable C3/Cz/C4 log-covariance models on both cohorts, with earlier 60-second unlabeled reference excluded from scoring. No changes to live SDK or earlier command stack. Output aggregate metrics and file hashes only; see [research protocol](../benchmarks/v2.8.0/README.md).

## v2.9.0 — OpenBMI cross-date offline experiment

Run `python -m neuroai.openbmi_benchmark --workers 4` after installing the benchmark extra. It downloads the pinned OpenBMI NEMAR BIDS subset (~6 GB), verifies the versioned file manifest, and writes aggregate scores only. Use `--preloaded` to avoid downloads. The experiment is cue-segmented, not a streaming command decoder: first-day personalized heads, chronological held-out hard-negative fitting, first-60-second unlabeled day-two covariance alignment, and a separate policy-development and independent audit cohort. The existing SDK and command policies remain unchanged. See [protocol and actual results](../benchmarks/v2.9.0/README.md).

## v3.0.0 — Large-scale OpenBMI cross-date drift diagnostics

The offline experiment is exposed as `python -m neuroai.openbmi_scale_benchmark --workers 12` (install benchmark dependencies first). It uses the version-pinned OpenBMI BIDS recordings, bounded-disk checksum-verified caching, exact prior baseline replay, drift routing, half/full alignment, independent subject-level risk audit and final one-time veto. Generate the aggregate report with `python -m neuroai.openbmi_scale_report`. See [v3.0 protocol](../benchmarks/v3.0.0/README.md). Neither the candidates nor the baseline are validated for real-world actuation, and the existing live SDK policy is unchanged.

## v3.1.0 — Personalized spatial conflict decoder

Run `python -m neuroai.openbmi_spatial_benchmark --workers 12` from repository root with benchmark dependencies (or `--preloaded` with verified v3.0 and v3.1 caches). Covariance-space CSP-style filters, conditional left/right classifier, matched tangent controls, separate bilateral verifier, fixed chronological split and new online-run retrospective challenge. `python -m neuroai.openbmi_spatial_report` generates an aggregate report. See [protocol](../benchmarks/v3.1.0/README.md). No change to live SDK or physical command behavior.
