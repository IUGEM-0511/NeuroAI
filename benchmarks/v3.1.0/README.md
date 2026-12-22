# NeuroAI v3.1.0 — Personalized band-covariance spatial separation and bilateral conflict decoder

## Locked protocol

Reuse the checksum-verified v3.0.0 cache for the 104 original offline-training BDFs (54 people, 50 paired days). New recording challenge: obtain 18 previously unscored second-session online test-phase BDFs, `acq-test_run-4`, same OpenBMI NEMAR nm000338 v1.0.5. Fixed online audit of 12 participants and final test of six participants; these are **new recordings of already evaluated people**, not new subjects. Online feedback is a distinct task condition and a recorded offline replay, not a live NeuroAI test. Keep all previously reported v3.0 controls; exact prior baseline, fixed aligned-hard and v3 frozen candidate replay verified across old development, audit and test groups before reporting. Prior day-two offline 42 people are retrospective replay only. No policy fit uses either the online or retrospective audit/test labels.

- Four donors’ day-one first 60 trial identities only; personalized training first 60 day-one trial identities of each target, donor/personal mass 50/50. The disjoint last 40 training-day trials provide frozen primary evidence for two symmetric class-specific verifiers. The first 60 s unlabeled reference and raw quality guards remain exactly those from v3.0. Fixation is a protocol-based proxy rather than demonstrated absence of subjective intent.
- Four band covariances (4–8, 8–13, 13–20, 20–30 Hz) and nine sensorimotor channels FC3, FC4, C1, C2, C3, Cz, C4, CP3, CP4. Existing shrinkage normalized band cross-spectral covariance for each 1.5 s window. Trace-normalize per band, class mean per person, equal donor mass. Group-reference transform, 10% additional isotropic shrinkage, generalized eigenvalue decomposition for two contrasts: movement (equal left and right means) vs fixation, right vs left. Two smallest/two largest generalized eigenvectors per band; log projected normalized power, averaged across two windows, 32 features. Group-only spatial filter control versus 50/50 source/personal class mean spatial filters. This is a covariance-space filter-bank CSP-style method, **not** an exact raw time-domain FBCSP implementation.
- Primary two-stage logistic models: movement gate trained with fixation 50%, each hand 25%; conditional right-vs-left head trained only on hand labels, balanced. Source and personalized spatial heads, matched tangent-space two-stage control, fixed arithmetic evidence fusion, agreement, and unlabeled next-day-reference aligned personalized spatial diagnostic. Fixed direct diagnostic movement score threshold .70 and conditional hand threshold .65. Classifier ranking outputs not calibrated probabilities. Conditional hand AUC and balanced accuracy calculated on quality-passing imagery only; accepted-command recall counts all instructed segments, including quality rejections. No time-series label leakage.
- Independent chronological verifier: fit left/right one-v-rest balanced logistic models on source/personal last 40 day-one identities, from frozen spatial, tangent and baseline evidence, discrepancies and product scores. Difficulty weights based only on frozen primary evidence. These paths share the same EEG channels and are not statistically independent signal sources.
- Symmetric candidate only recovers an abstention if both spatial and tangent heads agree on movement and class and corresponding verifier passes. May veto an existing accepted command with conflict and low verifier, but **never turn an accepted left directly into right or vice versa**. Invalid quality always rejects. Missing personal calibration support or day-one reference disables candidate exactly.
- Select from 81 combinations of movement threshold .55/.65/.75, hand .60/.70/.80, verifier .65/.80/.90, veto floor 0/.25/.40. Only eight previous development participants used for selection. Require nonnegative net gain for both true hand classes and positive combined gain; **zero new wrong trial identities in all four true→predicted error pairs** (fixation→left/right, left→right, right→left). Max combined gain, then smaller class gain, deterministic threshold tie. Frozen lock before reading online outcome labels. The fixed diagnostic conflict thresholds .65/.70/.80/.25 are not a test-tuned policy.
- Report retrospective and novel-run empirical comparisons, new-error people per pair, exact one-sided person-level bounds with alpha .0125 per pair, budget 10%. A rigorous fresh-subject gate would require at least 42 independent people with zero new errors across each pair, and the new 12-person online audit is insufficient even if zero; previously seen subjects are not independent new subjects. Statistical promotion always false. The selected research policy and existing live SDK remain unchanged. No new physical command or safety/clinical validation.

## Reproduction

```sh
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.openbmi_spatial_benchmark --workers 12
python -m neuroai.openbmi_spatial_report
python -m unittest discover -s tests -p 'test_spatial_conflict_v31.py' -v
```

Use `--preloaded` with v3 offline and v3.1 online verified caches. The new online downloader uses distinct run-4 identities, per-file SHA-256, checksummed private covariance cache and temporary raw-file deletion only after verification. New public results contain only group-level aggregates; raw EEG, subject-level outcomes, individual trial outputs, source-file manifest, feature caches and weights remain local. The manual GitHub Actions workflow is not evidence of a completed remote validation.

Source: Lee, M.-H. et al. (2019), *GigaScience*, https://doi.org/10.1093/gigascience/giz002; data https://doi.org/10.5524/100542; NEMAR BIDS https://doi.org/10.82901/nemar.nm000338; pinned https://data.nemar.org/nm000338/v1.0.5/. Dataset metadata GPL-3.0, original article CC BY 4.0; MIT covers original NeuroAI code only.

## Actual results

18/18 new online-feedback BDFs (90 files including sidecars; 5,699,290,171 bytes), no substitutions, all raw source files hashed. 54 people in total across 122 original BDFs, including the 104 previously acquired offline recordings. The new-record challenge contains 3,600 day-two protocol segments (900 left, 900 right, 1,800 fixation proxy; 294 quality rejects). The aligned diagnostic preserved day-one reference when online prefix support was insufficient. All v3.0 baseline and named control counts matched exactly on every previous group.

### Conditional left/right separability (median per-person AUC / balanced accuracy)

Quality-passing left/right only, no movement or confidence rejection used for this diagnostic. Baseline right-minus-left score margin is a matched *hand-only* metric, distinct from the previous v3 right-minus-maximum-negative metric.

| Method | 42-person retrospective AUC / BAcc | 18 new recording AUC / BAcc | 6 final online runs AUC / BAcc |
|---|---:|---:|---:|
| Baseline right-minus-left | .629 / .593 | .666 / .607 | .599 / .565 |
| Source CSP | .645 / .590 | .666 / .604 | .612 / .579 |
| Personal CSP | .663 / .615 | .659 / .582 | .648 / .571 |
| Aligned personal CSP | .651 / .614 | .663 / .590 | .636 / .580 |
| Tangent two-stage | .615 / .564 | .656 / .620 | .601 / .555 |
| Fixed two-stage fusion | .654 / .602 | .669 / .606 | .618 / .590 |

Personal filters improve retrospective AUC by .034 and final six-run AUC by .049, but not aggregate AUC in the new online condition (.659 vs .666). No claim of robust generalized superiority. Across 18 new online runs there were 28 conflicting hand predictions among 352 simultaneous active spatial/tangent outputs, illustrating the need for explicit conflict rejection.

### New online runs pooled descriptive results (18 known participants)

All instructed segments including quality rejections. Total wrong is the sum of the four left/right error pairs.

| Method | Correct left / 900 | Correct right / 900 | Fix→L | Fix→R | L→R | R→L | Total wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen baseline | 264 | 211 | 147 | 102 | 67 | 136 | 452 |
| v3 hard-fixed | 264 | 229 | 147 | 106 | 70 | 136 | 459 |
| Source CSP | 97 | 171 | 39 | 63 | 78 | 50 | 230 |
| Personal CSP | 176 | 208 | 72 | 78 | 88 | 91 | 329 |
| Aligned personal CSP | 189 | 231 | 122 | 90 | 87 | 68 | 367 |
| Tangent two-stage | 204 | 144 | 75 | 59 | 47 | 98 | 279 |
| Fixed fusion | 180 | 164 | 60 | 40 | 47 | 80 | 227 |
| Conflict agreement | 109 | 91 | 29 | 23 | 17 | 55 | 124 |
| Frozen v3.1 candidate | 265 | 211 | 147 | 102 | 67 | 133 | 449 |
| **Selected fallback** | **264** | **211** | **147** | **102** | **67** | **136** | **452** |

Personal spatial features reduce right-as-left errors relative to baseline (136→91) but increase left-as-right (67→88) and lose 91 net correct hand outputs. Fixed fusion halves aggregate errors (452→227) at cost of 131 fewer correct hand outputs; do not interpret lower coverage as generalized improvement. On 42-person retrospective day-two offline runs the frozen candidate gains six net true hand outputs, removes three wrong, adds zero new wrong identities. On the 18 novel runs combined it gains one net correct hand output and removes three wrong with zero new wrong identities.

### Risk screen

Development selected one threshold tuple (.75 movement, .60 hand, .90 verifier, .25 veto) from six eligible of 81 combinations, +1 left correct and zero new wrong. Retrospective 36-person screen: +4 correct left, +3 correct right, three wrong removed, zero newly wrong, illustrative upper bound 11.46% per wrong pair (previously evaluated participants). New 12-person online audit: +3 correct left, no new wrong and no right change, empirical pass, bound 30.59% per pair, not a statistically sufficient fresh cohort. New 6-person online final test: two correct-left outputs lost, three right-as-left errors removed, zero new wrong, no right gain, empirical failure. Statistical promotion remains false; no post-test threshold tuning and no real-time path change.

372 automated tests passed locally (349 prior + 23 new). Wheel and sdist built successfully; full cached benchmark computed in 21.33 s excluding acquisition/extraction. See [metrics.json](metrics.json), [report.html](report.html), [frozen_policy.json](frozen_policy.json), the locally generated source-file manifest (not published).
