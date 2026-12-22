# NeuroAI v3.0.0 — Large-scale OpenBMI cross-date validation and individual drift

## Frozen study design

The study uses the public OpenBMI (Lee2019-MI) NEMAR BIDS derivative, nm000338 v1.0.5, one offline training run (`acq-train_run-1`) per session, with the same nine sensorimotor channels, two non-overlapping 1.5 s windows, guard, and preprocessing as v2.9.0. OpenBMI has 54 people; planned acquisition is 104 original BDFs (source people 1–4 day 1 only; all other people both days). The additional online-test run, other paradigms, and explicitly recorded artifacts/rest are not included. Named BIDS trial types are validated, not numeric MAT label IDs. Fixation segments are a protocol-inferred negative proxy, not demonstrated unconstrained resting state. Both classes and quality rejections remain in the denominators.

| Role | Subject IDs | Plan | Use |
|---|---|---:|---|
| Source donors | 1–4 | 4 | Same v2.9 source heads, day 1 |
| Development | 5–12 | 8 | Previously seen v2.9 development/audit/test; **all now development only**, never fresh evidence |
| Fresh independent audit | 13–48 | 36 | One frozen candidate; independent subject-level risk screen |
| Fresh final test | 49–54 | 6 | One final empirical veto, fixed policy, no tuning |

The earlier v2.9 metrics, for every previous group and all five diagnostic methods, must reproduce exactly before v3 selection. For each personalized participant, the first 60 day-one trial identities train the base heads with the donor source data (50/50 source and personal mass); last 40 train the verifier using frozen base scores on unseen chronological trials. If a personal calibration block has no passing sample of a required class, use donor-only baseline with adaptation disabled and retain the person in evaluation. This fallback is explicit and is not a reason to exclude a difficult subject.

First 60 seconds of both dates are unlabeled and never scored. At least 30 of forty completed quality-passing windows are required for each reference. When either reference is unavailable or personal calibration is unavailable, the adaptive and rescue/veto alternatives exactly preserve baseline. Day-two labels are never used for fitting either head or adaptation.

## Drift measurement, routing and alternatives

- Compare log-Euclidean band covariance references: reference matrix is the inverse square root of a log-Euclidean covariance mean. Recover log covariance as `-2 log(reference)`; compute per-band Frobenius distance divided by sqrt(9), then RMS over four bands. Report prefix quality and median per-channel signal standard deviation ratio separately. No scored labels enter the drift feature.
- Partial alignment uses log-Euclidean interpolation of references with an adaptation strength of 0.5; full alignment 1.0. Evaluate both at same fixed decoder threshold 0.70. Right-specific hard verifier, uniform negative verifier, and v2.9 frozen candidate remain explicit comparison methods. Drift-conditioned routes use source/development median distance, fixed before independent audit: all available people, low (≤ median), or high (> median). A fixed high-drift half-alignment diagnostic is always reported; it is not promoted based on test metrics.
- One v3 candidate from 360 fixed combinations: strengths 0.5/1.0, three routes, 60 existing v2.9 rescue/verification/veto cutoffs. Cannot overwrite accepted left, relabel rejected quality failures, or fit test labels. Require positive net true right gain and **zero newly false right trial identities** in each true negative class in development (stronger than net count). Choose max true right gain, fewer routed people, lower strength, then deterministic thresholds/route. Margins and scores are ranking values, not calibrated probabilities.
- Development freezes *one* policy. Audit on 36 distinct new people requires same empirical gain with no added false trial identities and simultaneous one-sided exact person-level bounds (alpha=.025 each) of ≤10% for probability of any newly false-right segment in each negative class. With all 36 and zero affected people the bound is ~9.74%; it is not a confidence limit for the absolute baseline error or a hardware/clinical guarantee. No candidate, missing audit support, nonzero added error or no right gain fails closed.
- Six final fresh people receive the same frozen candidate, once, with no threshold retuning. A final conservative empirical veto also requires complete six-person support, positive true-right gain and no added false right. Release (research-only) requires both audit and test gates. No changes to live SDK or earlier virtual command stack. Baseline is not implied to meet any absolute safety target.

## Pipeline failure diagnostics

Partition every true-right trial into: accepted correct right; raw quality rejected; wrongly accepted left; fixation score dominant; left score dominant below threshold; right score dominant but below threshold. The sum equals all true-right trials including rejects. Raw quality reasons (nonfinite, peak-to-peak >300 μV, flat <0.1 μV standard deviation) may overlap. Inspect day-one held-block base recall and day-two recall, person-level drift, per-person changes under half/full alignment, pre-frozen low/high strata, and exploratory subject-level bootstrap intervals and Spearman rank associations. Predeclared baseline-only threshold cutoffs .50/.60/.70/.80/.90/.95 expose the recall/false-right relationship; score-margin AUC separates valid right versus each true negative stratum. These diagnostics are not tuned or used to change the frozen policy. Also report physiology-inspired C3/C4 mu/beta band power laterality AUC computed post-hoc with labels solely as a diagnostic. These are diagnostic mechanisms and associations, **not proof of causal physiological origin** such as fatigue, mood, attention or electrode displacement. Need artifact recordings, experiment metadata and controlled interventions to establish physical causes.

## Reproduce

```sh
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.openbmi_scale_benchmark --workers 12
python -m neuroai.openbmi_scale_report
python -m unittest discover -s tests -p 'test_drift_aware_v30.py' -v
```

Full acquisition transfers roughly 30 GB, but the bounded-disk downloader uses temporary per-job directories, SHA-256 of all BDF/sidecars, verifies existing v2.9 and v3 pinned hashes, extracts local nonpublic covariance caches, validates their checksums, then removes only its own temporary originals. Keep enough space for parallel raw downloads. Restart acquisition to resume verified caches. The public project contains aggregate reports and source-file manifests, not raw EEG, individual trial traces, feature caches or learned weights. `--preloaded` skips download. `--freeze-only` freezes development before audit/test; `--allow-incomplete` reports missing recordings explicitly and cannot pass the full audit/test screen. For versioned reproducibility, the default planned split cannot be changed at the command line. No outcome-based substitution.

## Source

Lee, M.-H., Kwon, O.-Y., Kim, Y.-J., et al. (2019). EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy. *GigaScience*, 8(5). https://doi.org/10.1093/gigascience/giz002; original data https://doi.org/10.5524/100542. NEMAR BIDS derivative https://doi.org/10.82901/nemar.nm000338; pinned https://data.nemar.org/nm000338/v1.0.5/. Original study CC BY 4.0, dataset metadata lists GPL-3.0; MIT covers original NeuroAI code only, no EEG redistribution.

## Actual full-cohort results

All 104 planned original BDFs and 416 sidecars, 29,497,097,852 bytes total, acquired and hashed (no missing records or substitutions). All 54 people represented (50 two-date pairs plus four day-one donors); 42 are entirely new independent people for this version, 36 audit and six test, 8,400 scored second-day segments (2,100 right, 2,100 left, 4,200 fixation proxy). All previous v2.9 methods reproduced exactly across the three old groups. The frozen development choice was full alignment only for available low-drift people (median cutoff 0.22852610661352535), rescue 0.50, verifier 0.90, no veto; 4/360 candidates passed development strict screen. Two fresh participants (34 and 43) lacked one/both qualifying prefix references, so all adaptive paths preserved baseline. Source 3's day-one reference used identity fallback as in v2.9.

### Fresh audit + final test pooled for descriptive comparison only (42 people)

| Method | Correct right / 2100 | Right recall | Left → right / 2100 | Fixation → right / 4200 | Total false right |
|---|---:|---:|---:|---:|---:|
| Day 1 frozen baseline | 525 | 25.00% | 230 | 209 | 439 |
| Day 2 full alignment | 650 | 30.95% | 313 | 314 | 627 |
| Day 2 half alignment | 588 | 28.00% | 266 | 248 | 514 |
| Full aligned uniform verifier, fixed | 594 | 28.29% | 228 | 208 | 436 |
| Full aligned hard-negative verifier, fixed | 566 | 26.95% | 211 | 193 | 404 |
| Half aligned hard-negative verifier, fixed | 521 | 24.81% | 202 | 164 | 366 |
| High-drift half hard-negative, fixed | 537 | 25.57% | 222 | 197 | 419 |
| Frozen v2.9 candidate | 551 | 26.24% | 238 | 214 | 452 |
| Frozen v3 development candidate | 539 | 25.67% | 234 | 214 | 448 |
| Selected fallback | 525 | 25.00% | 230 | 209 | 439 |

The fixed hard-negative verifier recovered 41 net correct rights while removing 35 net false rights relative to the baseline, but introduced 67 newly false trial identities (41 fixation and 26 left) while removing 102. This is a useful diagnostic, **not** a policy that passed the new-error risk screen. The high-drift half diagnostic likewise recovered 12 net correct rights, reduced total false rights by 20 but introduced new error identities. No post-test candidate switching.

### Independent gate and final test

Frozen v3 candidate gained 4 true rights, zero new false rights in the 8-person development group. In the 36-person audit it gained 14 true rights (467→481), while adding 5 fixation→right and 4 left→right events; five people and three people, respectively, experienced new errors. Simultaneous one-sided subject-level upper limits were 29.50% and 22.47% (budget 10%). Independent empirical/statistical audit failed. Final 6-person one-time test: the candidate gained zero and added zero errors; no positive gain. Release vetoed; selected research fallback exactly matches baseline.

| Method | Final test correct right / 300 | Left → right / 300 | Fixation → right / 600 |
|---|---:|---:|---:|
| Day 1 frozen baseline | 58 | 53 | 72 |
| Full alignment | 75 | 58 | 71 |
| Half alignment | 66 | 56 | 71 |
| Uniform verifier fixed | 71 | 47 | 66 |
| Hard-negative verifier fixed | 68 | 45 | 61 |
| Half hard-negative fixed | 59 | 43 | 62 |
| High-drift half hard-negative fixed | 60 | 47 | 67 |
| Frozen v2.9 candidate | 59 | 55 | 72 |
| Frozen v3 candidate | 58 | 53 | 72 |
| Selected fallback | 58 | 53 | 72 |

### Where the frozen model misses true-right segments

Of 2,100 instructed right-hand imagery segments across 42 fresh people, 525 accepted correctly; 1,575 missed (including wrong accepted left).

| Pipeline outcome among missed right | Count | Share of misses |
|---|---:|---:|
| Fixation dominates score | 465 | 29.52% |
| Left dominates score below cutoff | 328 | 20.83% |
| Wrong left accepted | 318 | 20.19% |
| Right dominates but below cutoff | 388 | 24.63% |
| Raw signal quality guard rejects | 76 | 4.83% |

Other-class dominance (1,111/1,575, 70.54%) is the largest observed computational bottleneck, not a physiological diagnosis. Quality flags on rejected right segments: 76 amplitude, 0 nonfinite, 0 flat; threshold is the preset screening rule, not a clinical artifact definition. Lowering the baseline cutoff from 0.70 to 0.50 recovers 339 correct rights (525→864) but adds 516 false rights (439→955), so confidence threshold relaxation alone is not a solution. Valid-segment score-margin AUC medians: right vs left 0.603, right vs fixation 0.754 (chance 0.5). Class separation is weaker for distinguishing the hands.

### Individual drift

40 of 42 fresh people had a paired reference; 23 low and 17 high relative to frozen development threshold. Full alignment improved right recall for 22, worsened 13, unchanged 7; half improved 22, worsened 9, unchanged 11. Full mean gain +5.95 pp (exploratory 95% person-bootstrap interval [1.28, 10.76] pp), half +3.00 pp ([0.71, 5.38] pp); both raise aggregate false-right counts. Day-one held baseline recall vs day-two baseline recall Spearman rho 0.565, day-two laterality AUC vs day-two recall 0.461, prefix drift vs full alignment gain 0.075, prefix drift vs cross-day baseline change -0.291, quality rejection rate vs recall -0.359. These descriptive associations suggest personal class separability matters; prefix drift alone is a weak predictor of alignment benefit. No claim of causal emotion, fatigue, electrode displacement, or ability to distinguish subjective intention.

349 tests (326 prior + 23 new) passed locally; Python wheel/sdist built and package modules verified. Full cached benchmark completed in 6.47 CPU wall-clock seconds, excluding raw acquisition/feature extraction. Manual workflow included, not a claim that remote CI ran. See [metrics.json](metrics.json), [report.html](report.html), [frozen_policy.json](frozen_policy.json), and [openbmi_manifest.json](openbmi_manifest.json).
