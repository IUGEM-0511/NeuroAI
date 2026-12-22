# NeuroAI v2.6.0 — Group-exclusive cross-fitted correctness & risk/coverage stability

**Offline EEG research only. No device-control, clinical, prospective or
statistical safety guarantee.** Aim: recover valuable motor-imagery
classifications without incrementing any class-specific observed risk.

## Reproduce

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.crossfit_trust_benchmark --workers 3
python -m neuroai.crossfit_trust_report
python -m unittest discover -s tests -v
```

With `--preloaded`, require all previous BNCI 2014-001 / BCI IV 2a MAT
and PhysioNet EEG Motor Movement/Imagery rest EDF data plus S050–059
R01/R02 (20 additional EDF recordings). Otherwise the benchmark downloads
all required recordings. The [extra-rest manifest](extra_rest_manifest.json) records source URLs, file
sizes and SHA-256 of the 20 newly downloaded records. No individual EEG, fitted
parameters or data files committed. See [v2.5 protocol](../v2.5.0/README.md).

## Disjoint crossfit protocol

Outer task test remains nine held-person folds, source expert models
trained on other 8 T sessions, target T1–3 personal heads, T4 mixture
and local correctness detector, T5 frozen gate selection, independent
T6 audit, E untouched by fitting or choice of thresholds. Source and
target model seeds, noise seeds, 17 EEG channels, 250 Hz, 1.5-s windows
and 0.5-s stride match v2.5. Same E original, 10 µV white, mixed synthetic
artifacts, and artificially coupled measured EOG. Same 9 task
participants and E sessions (not a new prospective task cohort).

New detector crossfit blocks use three fixed groups: G0=(1,2,3),
G1=(4,5,6), G2=(7,8,9). For target in G0 only the reciprocal G1→G2
and G2→G1 source/donor pairs are used, likewise for other groups. Each
inner encoder (CSP and causal TCN) trains on 3 source participants'
T sessions only. Geometry features use the existing personal T1
reference. Donor heads use only that donor's T1–3 plus the distinct
source group, with S060–064 training rest. Score the donor's T4–6,
raw uncalibrated heads and causal features; no donor T4–6 supervised
fit of that encoder/head, no target-group data in either crossfit
encoder source or donor scores. Six distinct donor people per target.
The three inner encoders and six directed donor arrays are precomputed
and reused with explicit outer target group exclusion. The inner 3-person
source differs from the outer 8-person model; domain mismatch may hurt
ranking. Donor training recordings and augmented copies are correlated.

Rest split: new S050–059 R01/R02 (20 independent real recordings,
10 participants) used **only as extra detector negatives** scored by
frozen outer heads. Not used by expert heads, gate, audit or E. Existing
training rest S060–079 (inner uses S060–064), mixture S080–083, gate
S084–086, audit S087–089, held-out rest test S090–109 (both eyes).
The new rest data is disjoint in participants from all old splits;
rest label is a background proxy, not verified mind state. No additional
new motor-imagery cohort was acquired.

## Detector and new prespecified candidate variants

Use the same raw head activity/motor probability, margin, joint score,
causal previous-window features and quality stratum as v2.5. Keep one
quality-valid, non-gross row per 3 full strides; no future or label
features. Train separate regularized binary logistic models (C=.25)
for candidate correctness, StandardScaler and weighted block samples
with fixed mass .35/.35/.20/.10 for the two donor groups, local T4 plus
mixture-rest, new detector-only rest. Balance positive and negative
within each block where present. All-negative rest receives its fixed
negative weight. Two group-specific models independently fit each
donor block. Right-hand specialist uses the same blocks but balances
each negative true state (idle/L/F/T, where present), triples weight
of hard negatives (at least one active expert winner right), normalizes
within true-negative state. Rankings are not calibrated probabilities.
Group models are distinct, not statistically independent; donor
predictions share source participants and rest.

| Variant | Score | Additional rescue condition |
|---|---|---|
| crossfit | weighted pooled correctness | existing v2.5 constraints |
| right_guard | pooled score, right lowered by min with specialist | right: both donor group winners, previous completed same winner/stratum, ≥2 active agreeing experts, candidate margin ≥.05 |
| stable | same score as right_guard | apply both-group agreement, previous completed same winner/stratum and ≥2 experts to all classes |

Keep existing v2.5 veto grid and rescue grid, add seven T5-only score
quantiles (.50/.65/.75/.85/.90/.95/.98) among eligible candidates for
each class; deduplicate and freeze up to three distinct candidate masks
per emitted class on T5. Prioritize worst-condition gain, number of
conditions with gain, total gain, fewer errors/alterations. Check exact
true/emitted class window risk by condition and quality stratum, no
novel wrong trial identity per pair, no higher rest risks by
recording/stratum, and nonnegative correct gain per condition. For
right_guard's right class and stable's all classes, additionally
require positive correct gain in at least two perturbation conditions
and added correct windows in at least two distinct trial identities
**within one condition** (cannot count augmented versions of a single
trial as independent support) on T5 and T6. Shift requires supported
stratum. Independent T6 first passing precommitted candidate or unchanged
v2.4 separated reference. Gate primary reference vs audited T6
reference, no relabeling, original conflicts stay abstained; only
originally unoccupied windows may be rescued. No new E policy tuning.

All five v2.4 and three v2.5 control methods are freshly refit on identical
outer models and replays, with v2.4 separated as the main reference.
Compare exact per-pair window/trial deltas, correct/negative
removal/additions, class results, external rest and strict task gains
per fold and overall; pooled counts may hide fold differences. No new
wrong trial identities on gate/audit, but E diagnostic checks *counts*
rather than enforcing identities; never assume guarantees transfer.

Risk/coverage diagnostic: for actual reference positive E outputs and
right-hand emitted subset, compare local v2.5, pooled crossfit and
right-guard **score** (not actual policy mask). AUROC and AP measure
correctness ranking; show mean/min fold AUC for folds containing both
outcomes. Fixed cutoffs .50/.70/.80/.90/.95 report retained reference
positives, error count, coverage, risk among retained, and worst
participant risk among folds retaining ≥5 outputs. Report number of
supported folds; zero retained has undefined risk, not zero risk. These
diagnostics are descriptive; never choose cutoff or method on E.
Windows overlap and noise conditions are repeated versions of the same
underlying records; no verified intent, hardware or prospective safety.

## Independent test results

9 participants, 12,132 labeled windows per condition, 40 held-out real rest recordings and 43,164 correlated model-window passes. CPU benchmark 511.5 s; 272/272 regression tests passed.

Mean detector training rows per target: 532.1 local v2.5 vs 5138.9 v2.6 (3878.7 donor, 532.1 local, 728.1 additional rest); not independent physical trials. New rest manifest records 20 real files.

| Method | Original idle false / wrong / correct | White idle false / wrong / correct | Mixed idle false / wrong / correct | EOG idle false / wrong / correct |
|---|---:|---:|---:|---:|
| Separated spatial/time rescue | 0.08%/0.33%/2.74% | 0.12%/0.09%/0.42% | 0.04%/0.12%/0.46% | 0.04%/0.16%/1.01% |
| Trust net gain | 0.08%/0.34%/2.79% | 0.16%/0.11%/0.48% | 0.04%/0.14%/0.49% | 0.04%/0.18%/1.02% |
| Group crossfit pooled | 0.08%/0.40%/3.39% | 0.20%/0.12%/0.64% | 0.08%/0.20%/0.66% | 0.04%/0.19%/1.32% |
| Right-hand specialist guard | 0.08%/0.38%/3.30% | 0.12%/0.09%/0.56% | 0.08%/0.15%/0.58% | 0.04%/0.18%/1.27% |
| All-class stability guard | 0.08%/0.33%/2.85% | 0.12%/0.09%/0.49% | 0.08%/0.12%/0.50% | 0.04%/0.16%/1.01% |

Idle false denominator: valid idle; wrong and correct: valid active.

- **Group crossfit pooled:** strict task improvement (more correct windows, no increased exact wrong-pair window/trial or pooled false/wrong trial counts) in no condition. Each held-rest emitted-class count no higher in both eye conditions: True. Audit-approved participant-class pairs: 3/36.
- **Right-hand specialist guard:** strict task improvement (more correct windows, no increased exact wrong-pair window/trial or pooled false/wrong trial counts) in White 10 µV. Each held-rest emitted-class count no higher in both eye conditions: True. Audit-approved participant-class pairs: 2/36.
- **All-class stability guard:** strict task improvement (more correct windows, no increased exact wrong-pair window/trial or pooled false/wrong trial counts) in Original, White 10 µV. Each held-rest emitted-class count no higher in both eye conditions: True. Audit-approved participant-class pairs: 1/36.

All eight fresh prior controls reproduced historical complete confusion matrices and trial outcomes, including wrong pair trials. No E-based threshold selection, statistical bounds or safety guarantee.

### Correctness ranking

| Condition | Detector | All-output AUROC | Right-output AUROC | Right reference positives | Right correct |
|---|---|---:|---:|---:|---:|
| Original | v2.5 local | 0.8124 | 0.8727 | 112 | 103 |
| Original | v2.6 pooled | 0.8160 | 0.8533 | 112 | 103 |
| Original | v2.6 specialist | 0.7888 | 0.8468 | 112 | 103 |
| White 10 µV | v2.5 local | 0.7625 | 0.7684 | 24 | 19 |
| White 10 µV | v2.6 pooled | 0.8146 | 0.8526 | 24 | 19 |
| White 10 µV | v2.6 specialist | 0.7812 | 0.8737 | 24 | 19 |
| Mixed simulated artifacts | v2.5 local | 0.9266 | 0.8947 | 26 | 19 |
| Mixed simulated artifacts | v2.6 pooled | 0.9301 | 0.9549 | 26 | 19 |
| Mixed simulated artifacts | v2.6 specialist | 0.8916 | 0.9549 | 26 | 19 |
| Recorded EOG waveform injection | v2.5 local | 0.7738 | 0.6905 | 31 | 28 |
| Recorded EOG waveform injection | v2.6 pooled | 0.7887 | 0.8095 | 31 | 28 |
| Recorded EOG waveform injection | v2.6 specialist | 0.7590 | 0.7262 | 31 | 28 |

AUROC is discrimination, not calibration; right subset includes idle/wrong outputs. Fixed-cutoff risk/coverage with minimum-fold support is in [metrics](metrics.json) and [offline report](report.html).

### Right-hand-specific outcomes

| Condition | Method | Correct right | Wrong of true right | False outputs right | Net correct (all) | Added incorrect (all) |
|---|---|---:|---:|---:|---:|---:|
| Original | Separated spatial/time rescue | 103 | 9 | 9 | 0 | 0 |
| Original | Trust net gain | 107 | 9 | 10 | 4 | 1 |
| Original | Group crossfit pooled | 113 | 10 | 11 | 62 | 6 |
| Original | Right-hand specialist guard | 103 | 11 | 9 | 53 | 5 |
| Original | All-class stability guard | 103 | 9 | 9 | 10 | 0 |
| White 10 µV | Separated spatial/time rescue | 19 | 2 | 5 | 0 | 0 |
| White 10 µV | Trust net gain | 25 | 2 | 8 | 6 | 3 |
| White 10 µV | Group crossfit pooled | 27 | 2 | 10 | 22 | 5 |
| White 10 µV | Right-hand specialist guard | 19 | 2 | 5 | 14 | 0 |
| White 10 µV | All-class stability guard | 19 | 2 | 5 | 7 | 0 |
| Mixed simulated artifacts | Separated spatial/time rescue | 19 | 2 | 7 | 0 | 0 |
| Mixed simulated artifacts | Trust net gain | 22 | 2 | 8 | 3 | 1 |
| Mixed simulated artifacts | Group crossfit pooled | 26 | 2 | 12 | 19 | 8 |
| Mixed simulated artifacts | Right-hand specialist guard | 19 | 2 | 7 | 12 | 3 |
| Mixed simulated artifacts | All-class stability guard | 19 | 2 | 7 | 4 | 1 |
| Recorded EOG waveform injection | Separated spatial/time rescue | 28 | 6 | 3 | 0 | 0 |
| Recorded EOG waveform injection | Trust net gain | 29 | 6 | 5 | 1 | 2 |
| Recorded EOG waveform injection | Group crossfit pooled | 34 | 7 | 5 | 30 | 3 |
| Recorded EOG waveform injection | Right-hand specialist guard | 28 | 8 | 3 | 25 | 2 |
| Recorded EOG waveform injection | All-class stability guard | 28 | 6 | 3 | 0 | 0 |

### Held-out rest

| Method | Open false positive windows | Closed false positive windows |
|---|---:|---:|
| v2.2 matched | 0 | 0 |
| v2.3 temporal | 0 | 0 |
| Zero-negative rescue (no separate verifier) | 0 | 0 |
| Separate expert rescue | 0 | 0 |
| Separated spatial/time rescue | 0 | 0 |
| Trust veto only | 0 | 0 |
| Trust additive recovery | 0 | 0 |
| Trust net gain | 0 | 0 |
| Group crossfit pooled | 0 | 0 |
| Right-hand specialist guard | 0 | 0 |
| All-class stability guard | 0 | 0 |

[Exact metrics](metrics.json) · [Offline report](report.html) · [20 new rest recordings provenance](extra_rest_manifest.json)

### Interpretation and limitations

**Interpretation:** The stable arm adds 10 correct windows (264 → 274) on original data and 7 (40 → 47) with white noise, without increased protected error counts, but adds one false idle activation under mixed noise. The right-guard arm holds false right outputs at the reference counts in all four conditions, yet adds no correct right-hand windows; wrong directions on true right-hand windows increase under original and EOG conditions. No new arm meets the all-condition risk-neutral improvement objective. Cross-fitted correctness discrimination improves overall AUROC in all four conditions (right subset improves in three), but this does not establish calibrated or uniform subject-level risk.

All noise conditions reuse the same underlying held-session trials; their counts must not be pooled as independent observations. Additional data are real resting EEG only, not new labeled movement participants. Zero observed external-rest false positives is not a zero-risk guarantee. These are offline research windows, not executable actions or clinical validation.
