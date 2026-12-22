# NeuroAI v2.7.0 — Cross-dataset motor imagery and category-level risk

Offline research only. No medical/physical-control claim, no new SDK profile.
The objective is greater true right-hand recovery without **any additional
observed error** relative to v2.6 Stable, not maximizing forced accuracy.
Statistical source evidence is an extra screen, not a target-domain safety guarantee.

## New real data and partitions

- [PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/), R04/R08/R12 only: imagined left/right fist, not execution or bilateral tasks. T0 relaxation, T1 imagined left fist, T2 imagined right fist. Source participant IDs are not BNCI IDs. Use 17 shared named central electrodes in the exact BNCI order, convert volts to microvolts, take complete 1.5 s native windows on a 0.5 s grid, resample each with 25/16 polyphase to 375 points. Exclude transition-crossing windows and the first 0.5 s of imagery; quality screen is signal-only. Use the same floor-subtracted CAR band-power descriptors as the base system (90 features over 5 bands). No target-session fit or future-window data.
- PhysioNet S001–018 (54 files) **training**, S019–030 (36 files) source audit, S031–036 (18 files) external held-subject test. All disjoint from previous rest participants S050–109. Only source training data fit new source and pooled models. No new PhysioNet labels for feet/tongue are assumed. Full source/size/SHA-256 manifest; no EDFs or model weights shipped.
- BNCI 2014-001 (2a) nine people, full chronological T/E and exactly the four v2.6 E conditions. Original E is real EEG, other conditions are seeded perturbations of the same data (white/mixed simulated noise and contamination using measured EOG). T1–3 fit specialist; T5 selection, T6 audit with disjoint prior gate/audit rest. T4 reserved for existing mixtures/error detector. The baseline itself retains v2.6 T5/T6 decisions. Consequently T6 tests the newly selected addition against an already audited baseline, not a fresh out-of-sample estimate of baseline performance.
- v2.6 baseline refit unchanged; require exact stable confusion, trial counts, wrong-pair trial counts, and held-rest aggregate equality to commit 47122be72ee347873158637a9581eb1e920f4b50. E sessions were used in historical releases so this is matched held-session replay, not a new prospective BNCI test. External held PhysioNet people are new and not trained on. 40 held-out resting recordings from 20 different PhysioNet people (prior S090–109); correlated passes by nine trained models.

## Methods

Two weighted regularized logistic one-v-rest heads (left/right) on harmonized features. Each participant/domain receives predefined mass and each known negative class receives balanced weight. Per-target pooled source mass 45%, other eight BNCI T1–3 people 35%, own T1–3 20%. No use of PhysioNet audit/test or BNCI E labels in head training. Right proposals require the standalone source and pooled right heads to win, thresholded frozen v2.6 cross-fit correctness right score to win, at least one active expert vote, and matching previous completed-window eligibility and quality stratum. Only previously rejected (-1), unoccupied windows can be added. No relabel, no veto of existing decisions, no rescue of v2.4 reference conflicts or signal gaps/invalid/gross shift.

1. **Stable** — fresh v2.6 all-class stability reference.
2. **Candidate** — fixed (.50 source, .50 pooled, .65 correctness), exploratory and not risk-approved.
3. **Empirical** — select one of 54 predefined thresholds at T5, requiring zero additional labeled incorrect windows of every true negative state separately in each condition and zero additional audit-rest false activations. Need right gains in two conditions and at least two distinct trial identities in one condition. Choose greatest right gain with deterministic tie-break. Freeze one candidate; T6 independently repeat all conditions or fall back to **Stable**. No further search. Unknown-transition additions tracked in selection/audit, not deemed correct or reliably negative.
4. **Statistical** — Empirical must pass and source screening must pass at selected source threshold. Only the new right output may differ; other class outputs never change. Source-domain risk is defined as a person having at least one falsely emitted right among any labeled windows of a true negative class (left or relaxation) across three recordings. A person's many windows/runs count as one event, not independent samples. For each of 6 predeclared source thresholds and 2 true negative states compute exact one-sided Clopper–Pearson upper bound (alpha=.05/12, simultaneous Bonferroni family coverage >=95% assuming independent exchangeable source people). Fixed research screen upper <=10% for both categories; missing class/sample support fails closed. Even 0/12 leads to an upper bound greater than 10%—the design deliberately reports insufficient support rather than treating zero observed events as zero risk. This budget is an illustrative source-domain uncertainty screen, not a claim of zero added target risk. BNCI target-domain idle/left/feet/tongue errors are independently compared empirically in T5/T6/E. Correlated outer BNCI models and repeated noise conditions are not independent samples for confidence inference. No statistical guarantee of BNCI nonincrease, external deployment, unseen contexts, or true free-form intention.

Separately fit the zero-personalization models BNCI T1–3 only, PhysioNet train only, and 50/50 combined; evaluate identical untouched S031–036 complete imagery/rest windows with six fixed thresholds. Two hand outputs or reject; relaxation is a true negative label, not a predicted class. Report correct right, wrong right from left and relaxation separately, confusion, support and coverage. Including quality-screen failures in labeled denominator is conservative; no selection or retuning on held external test.

## Reproduction

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.transfer_risk_benchmark --workers 3
python -m neuroai.transfer_risk_report
python -m unittest discover -s tests -v
```

Use `--preloaded` to reuse locally verified public files. The full matched replay is CPU-intensive. Published aggregate outputs contain no individual EEG, parameters, identifiers beyond public study IDs, or per-window predictions.

## Actual real-data results

Downloaded and verified 108 EDFs (277,017,888 bytes); 12,132 quality-valid labeled BNCI windows per condition; 43,164 held-rest correlated model-window passes. All 293 automatic regression tests pass. Benchmark CPU wall time 545.5 s. Exact stable history verified, no E threshold selection.

New T5-selected policies: 2/9; after independent addition audit: 1/9; source statistical screen: 0/9. Source training people: 18; independent source audit: 12; external test: 6. The 0/12 exact simultaneous zero-event upper bound is 36.66%; at least 53 independent people with zero events would be needed for the fixed 10% upper-bound screen under exchangeability and this multiplicity correction. Not a guarantee of no increased target risk.

| Condition | Method | Correct all | False idle | Wrong direction | Correct right / true right | False right | Added correct / incorrect |
|---|---|---:|---:|---:|---:|---:|---:|
| Original real EEG | v2.6 Stable | 274 | 2 | 32 | 103/2400 | 9 | 0/0 |
| Original real EEG | Transfer candidate | 501 | 9 | 92 | 330/2400 | 76 | 227/67 |
| Original real EEG | Transfer empirical | 296 | 2 | 32 | 125/2400 | 9 | 22/0 |
| Original real EEG | Transfer statistical | 274 | 2 | 32 | 103/2400 | 9 | 0/0 |
| White 10 µV | v2.6 Stable | 47 | 3 | 9 | 19/2400 | 5 | 0/0 |
| White 10 µV | Transfer candidate | 124 | 14 | 57 | 96/2400 | 64 | 77/59 |
| White 10 µV | Transfer empirical | 55 | 3 | 12 | 27/2400 | 8 | 8/3 |
| White 10 µV | Transfer statistical | 47 | 3 | 9 | 19/2400 | 5 | 0/0 |
| Mixed noise | v2.6 Stable | 48 | 2 | 12 | 19/2400 | 7 | 0/0 |
| Mixed noise | Transfer candidate | 200 | 14 | 63 | 171/2400 | 70 | 152/63 |
| Mixed noise | Transfer empirical | 77 | 3 | 13 | 48/2400 | 9 | 29/2 |
| Mixed noise | Transfer statistical | 48 | 2 | 12 | 19/2400 | 7 | 0/0 |
| EOG contamination | v2.6 Stable | 97 | 1 | 15 | 28/2400 | 3 | 0/0 |
| EOG contamination | Transfer candidate | 255 | 8 | 52 | 186/2400 | 47 | 158/44 |
| EOG contamination | Transfer empirical | 113 | 1 | 16 | 44/2400 | 4 | 16/1 |
| EOG contamination | Transfer statistical | 97 | 1 | 15 | 28/2400 | 3 | 0/0 |

- Transfer candidate: positive strict empirical improvement in no condition.
- Transfer empirical: positive strict empirical improvement in Original real EEG.
- Transfer statistical: positive strict empirical improvement in no condition.

### Source audit

| Source cutoff | False-right people from rest / 12 | Upper | False-right people from left / 12 | Upper |
|---|---:|---:|---:|---:|
| 0.5 | 12/12 | 100.00% | 12/12 | 100.00% |
| 0.6 | 12/12 | 100.00% | 10/12 | 99.18% |
| 0.7 | 10/12 | 99.18% | 8/12 | 94.07% |
| 0.8 | 5/12 | 79.78% | 2/12 | 58.17% |
| 0.9 | 1/12 | 48.64% | 0/12 | 36.66% |
| 0.95 | 0/12 | 36.66% | 0/12 | 36.66% |

### Independent held source test

| Training | Fixed cutoff | Right correct / total | False right (rest / left) | Coverage |
|---|---:|---:|---:|---:|
| BNCI only | 0.50 | 397/616 | 805 (571/234) | 75.59% |
| BNCI only | 0.60 | 281/616 | 408 (280/128) | 42.37% |
| BNCI only | 0.70 | 104/616 | 76 (56/20) | 10.76% |
| BNCI only | 0.80 | 12/616 | 2 (1/1) | 0.86% |
| BNCI only | 0.90 | 0/616 | 0 (0/0) | 0.00% |
| BNCI only | 0.95 | 0/616 | 0 (0/0) | 0.00% |
| PhysioNet only | 0.50 | 277/616 | 528 (410/118) | 64.64% |
| PhysioNet only | 0.60 | 188/616 | 270 (205/65) | 30.93% |
| PhysioNet only | 0.70 | 92/616 | 93 (76/17) | 10.31% |
| PhysioNet only | 0.80 | 21/616 | 18 (14/4) | 1.57% |
| PhysioNet only | 0.90 | 0/616 | 2 (1/1) | 0.07% |
| PhysioNet only | 0.95 | 0/616 | 0 (0/0) | 0.00% |
| Combined domains | 0.50 | 293/616 | 444 (318/126) | 67.19% |
| Combined domains | 0.60 | 158/616 | 149 (109/40) | 23.10% |
| Combined domains | 0.70 | 40/616 | 16 (12/4) | 3.19% |
| Combined domains | 0.80 | 3/616 | 3 (2/1) | 0.22% |
| Combined domains | 0.90 | 0/616 | 0 (0/0) | 0.00% |
| Combined domains | 0.95 | 0/616 | 0 (0/0) | 0.00% |

### Held-out rest replay

| Eyes | Method | False active windows | False right windows |
|---|---|---:|---:|
| eyes_open | v2.6 Stable | 0 | 0 |
| eyes_open | Transfer candidate | 16 | 16 |
| eyes_open | Transfer empirical | 9 | 9 |
| eyes_open | Transfer statistical | 0 | 0 |
| eyes_closed | v2.6 Stable | 0 | 0 |
| eyes_closed | Transfer candidate | 18 | 18 |
| eyes_closed | Transfer empirical | 11 | 11 |
| eyes_closed | Transfer statistical | 0 | 0 |

[Exact results](metrics.json) · [Data provenance](imagery_manifest.json) · [Offline report](report.html)

Dataset citation: Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (v1.0.0), PhysioNet, https://doi.org/10.13026/C28G6P. Open Data Commons Attribution License v1.0. Raw data are not redistributed.

## Main finding

**Result interpretation:** The independent movement training contributes 7,952 labeled EEG windows from 18 source people (overlapping windows, not independent trials). Empirical transfer adds 22 correct right windows on original BNCI E (103 → 125, +21.36%) and no additional evaluated errors there; however, it adds 3/2/1 incorrect right outputs under white/mixed/EOG contamination and 9/11 false right outputs on held eyes-open/closed rest, despite passing T6 addition audit for one person. Thus it is not an all-condition risk-neutral improvement. The statistical arm falls back exactly to Stable and achieves no incremental recall. On the completely new held PhysioNet test at fixed threshold .70, combining domains reduces false right from 76 (BNCI-only) to 16 but also reduces correct right from 104 to 40 (616 true right). This is a risk/coverage trade-off, not better recall at equal risk. Source audit and E-window outcomes cannot establish deployment safety; transition windows remain unscored. Retain Stable as research reference.

