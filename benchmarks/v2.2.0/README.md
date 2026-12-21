# NeuroAI v2.2.0 — Class-conditional tiered risk and fallback

**Offline research experiment, not a device, medical or safety guarantee.**
Goal: improve *trustworthy* correct recognition, directly measuring wrong movement labels as well as idle false activity. Model complexity and training data are held fixed against refit v2.1 controls.

## Reproduce

From the project root with Python 3.12 and CPU Torch 2.8:
```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.tiered_risk_benchmark --workers 3
python -m neuroai.tiered_risk_report
```
Use `--preloaded` with the existing BNCI 2014-001 / BCI IV 2a MAT and PhysioNet EEG Motor Movement/Imagery rest EDF cache. Source links, preprocessing and artificial EOG coupling are described in the [v2.0 protocol](../v2.0.0/README.md) and [v2.1 protocol](../v2.1.0/README.md). No EEG or participant model files are committed.

## Chronological protocol

Same 9 held-participant folds; eight other participants' T runs fit the geometry, FBCSP and causal TCN experts. Held participant T runs 1–3 fit the personal heads; T4 fits mixtures and motor calibration; T5 is gate selection only; T6 audits the frozen candidate family. The same 3-run personal model serves every policy within a fold; no refit or tuning after audit. Disjoint external rest participants: S060–079 train, S080–083 mixture, S084–086 gate, S087–089 audit, S090–109 test. Same full independent E sessions and 40 rest recordings, 17 electrodes, 250 Hz, completed 1.5-s windows and 0.5-s stride, original, 10 µV white, mixed synthetic artifacts, and recorded EOG artificially coupled into EEG. EOG is an unseen stress condition, not ground truth for natural artifacts; no measured EMG or prospective cohort.

### Prespecified policies

- Fresh matched v2.1 quality-only, joint and tight risk gates, same source training seeds, same personal heads and chronology. Unlike v2.2, these constrain idle/rest risk but not direct wrong-direction errors. Historical joint metrics retained for reproducibility checks.
- **Class primary:** independent class-specific fusion and activity/motor/conflict/dwell thresholds selected on T5; reject a class if its primary audit fails.
- **Class fallback:** same primary, with two strictly nested precommitted alternatives. Guarded adds 0.04 to activity and motor confidence thresholds and at least 2-window confirmation. Conservative adds 0.08, at least two expert votes, +0.05 margin and at least 3-window confirmation. Thresholds capped at one; fusion and winning class unchanged. T6 checks all alternatives and picks the first passing tier, otherwise off. No further search. Different classes can pass different tiers. If multiple positive labels survive the gate, abstain. Invalid/gross-shift windows and missing approvals cannot emit movement. Shifted output requires support at both selection and audit. These class policies emit only positive motor labels or abstention, not explicit idle predictions; do not compare their coverage or accepted accuracy directly as if they used the same label set.

### Budget allocation (empirical, not statistical)

| Risk (worst observed group) | Full joint audit budget | Per emitted class budget |
|---|---:|---:|
| Idle windows as active | 5% | 1.25% |
| Idle trial any false movement | 10% | 2.5% |
| Rest windows (per recording and supported group) | 0.5% | 0.125% |
| Wrong positive direction per other true movement class | 8% | 2% |
| Trial with any wrong positive direction per other true class | 16% | 4% |

Each candidate is selected at 80% of its class allocation. Full budgets apply to independent audit. Window groups include condition, supported distribution strata and individual rest recordings. The wrong-direction denominator is each non-target true movement class, by condition and supported strata; trial groups use actual labeled trials within condition. Equal per-output-class allocations allow a conservative union bound on empirical joint risks for common evaluated groups. No assertion of a statistical confidence bound, downstream safety, or performance on a new population. The same audit data are used to check the three precommitted alternatives, so audit results can be optimistic from selection and sparse groups; E remains untouched until evaluation. Overlapping windows and repeated rest-recording passes are not independent observations.

Report exact positive-output precision (correct positive outputs / all positive outputs, including idle false; undefined if no positives) and movement errors from the 5×6 decision confusion table (true idle and four movements, predicted abstain/idle/four movements); direction error excludes rejected or predicted idle active windows. Correct-active and wrong-direction proportions use valid active windows; false-idle rate uses valid idle windows. Trial clean-correct means at least one correct movement and no wrong positive movement during active windows, not whole-trial correctness. Rest counts are model-window passes, not command events. No verification of actual intent or deployment safety. Forced balanced accuracy is provided only for matched global controls; a forced class-specific fusion is undefined.

## Independent test results

9 participants; 12,132 quality-valid labeled E windows per condition; 40 held-out rest recordings, 43,164 model-window passes. CPU benchmark 414.0s. 195/195 local automated tests passed.

### Exact movement decision metrics

| Method | Original idle false / wrong / correct | White idle false / wrong / correct | Mixed idle false / wrong / correct | EOG idle false / wrong / correct |
|---|---:|---:|---:|---:|
| v2.1 refit quality | 0.99%/3.21%/7.86% | 1.87%/2.19%/2.22% | 0.84%/2.11%/2.80% | 0.32%/1.57%/3.35% |
| v2.1 refit joint | 0.60%/2.08%/4.85% | 1.55%/1.78%/1.16% | 1.03%/1.52%/1.71% | 0.16%/0.75%/1.10% |
| v2.1 refit tight | 0.56%/2.51%/6.61% | 0.88%/1.47%/1.60% | 0.40%/1.21%/1.99% | 0.16%/1.06%/1.81% |
| v2.2 independent primary | 0.00%/0.20%/0.63% | 0.00%/0.04%/0.06% | 0.04%/0.09%/0.08% | 0.00%/0.16%/0.34% |
| v2.2 class fallback | 0.04%/0.26%/2.11% | 0.04%/0.04%/0.26% | 0.04%/0.10%/0.27% | 0.04%/0.16%/0.88% |

Idle false denominates valid idle windows; wrong and correct denominate valid active windows. Missing or idle active windows make up the remaining fraction. All values are distinct from forced five-class BA.

| Method | Original positive precision | White positive precision | Mixed positive precision | EOG positive precision |
|---|---:|---:|---:|---:|
| v2.1 refit quality | 69.36% | 45.34% | 54.56% | 66.94% |
| v2.1 refit joint | 68.43% | 34.78% | 48.81% | 58.24% |
| v2.1 refit tight | 71.38% | 48.58% | 60.25% | 62.14% |
| v2.2 independent primary | 76.25% | 60.00% | 44.44% | 68.75% |
| v2.2 class fallback | 88.65% | 83.33% | 70.27% | 84.16% |

Positive precision measures correct movement decisions among all positive decisions (including wrong movement class and idle false positives). It is undefined for a silent gate.

| Method | Original clean-correct trial / wrong trial | White clean-correct / wrong | Mixed clean-correct / wrong | EOG clean-correct / wrong |
|---|---:|---:|---:|---:|
| v2.1 refit quality | 16.09%/9.80% | 5.57%/7.01% | 7.60%/6.88% | 8.32%/4.77% |
| v2.1 refit joint | 11.19%/6.59% | 3.67%/6.00% | 4.86%/5.07% | 3.12%/2.36% |
| v2.1 refit tight | 14.15%/7.18% | 4.52%/5.19% | 5.66%/3.93% | 5.15%/3.00% |
| v2.2 independent primary | 1.86%/0.72% | 0.21%/0.17% | 0.34%/0.38% | 1.01%/0.55% |
| v2.2 class fallback | 5.49%/0.93% | 0.84%/0.17% | 0.89%/0.42% | 2.70%/0.55% |

| Emitted class | Primary selected | Guarded | Conservative | Disabled |
|---|---:|---:|---:|---:|
| Left hand | 2 | 4 | 3 | 0 |
| Right hand | 2 | 2 | 5 | 0 |
| Feet | 4 | 5 | 0 | 0 |
| Tongue | 1 | 2 | 4 | 2 |

A class can pass while emitting no movement. Audit choices are not test recalls.

| Method | Eyes-open active errors / all passes | Eyes-closed active errors / all passes |
|---|---:|---:|
| v2.1 refit quality | 5 (0.0232%) | 6 (0.0278%) |
| v2.1 refit joint | 0 (0.0000%) | 0 (0.0000%) |
| v2.1 refit tight | 0 (0.0000%) | 0 (0.0000%) |
| v2.2 independent primary | 0 (0.0000%) | 0 (0.0000%) |
| v2.2 class fallback | 0 (0.0000%) | 0 (0.0000%) |

### Interpretation

The class fallback restores 25 of 27 primary-rejected participant-class pairs (9/36 primary passes, 34/36 any-tier passes). It improves correct-active recall relative to class-only primary in all four stress conditions, but not without some additional idle or direction risk. Against the refit v2.1 gates, it reduces both idle false and wrong-direction rates in every condition and improves positive-output precision, **but correct-active recall is lower in every condition**. For 10 µV white noise, strict v2.1 yields 154 correct movement outputs, 141 wrong positive movements and 22 idle false positives (48.58% positive precision); class fallback yields 25 correct, 4 wrong movements and 1 idle false positive (83.33% precision). These are correlated window counts, not independent commands. The improvement in positive precision comes with significantly fewer recognized movements. Both new variants and refit joint/tight produce no positive labels on the finite 43,164 rest model-window passes. No overall same-risk recall breakthrough and no deployment guarantee. Next work should use less wasteful risk allocation and independent multi-session calibration, with precommitted matched-risk thresholds and trial-level uncertainty; do not relax test thresholds using E outcomes.

- Fallback vs v2.1 refit quality: strict improvement in correct-active recall with no increase in either observed idle false or wrong-direction window rate in no condition; not demonstrated in Original, White 10 µV, Mixed simulated artifacts, EOG injection. This is per-condition empirical comparison, not a claim of joint trial/rest risk dominance or confidence bounds.
- Fallback vs v2.1 refit joint: strict improvement in correct-active recall with no increase in either observed idle false or wrong-direction window rate in no condition; not demonstrated in Original, White 10 µV, Mixed simulated artifacts, EOG injection. This is per-condition empirical comparison, not a claim of joint trial/rest risk dominance or confidence bounds.
- Fallback vs v2.1 refit tight: strict improvement in correct-active recall with no increase in either observed idle false or wrong-direction window rate in no condition; not demonstrated in Original, White 10 µV, Mixed simulated artifacts, EOG injection. This is per-condition empirical comparison, not a claim of joint trial/rest risk dominance or confidence bounds.
- Fallback vs v2.2 independent primary: strict improvement in correct-active recall with no increase in either observed idle false or wrong-direction window rate in no condition; not demonstrated in Original, White 10 µV, Mixed simulated artifacts, EOG injection. This is per-condition empirical comparison, not a claim of joint trial/rest risk dominance or confidence bounds.
- Primary passes: 9/36 participant-class pairs; any approved tier: 34/36. Restored pairs: 25. This counts approvals, including potentially silent gates.
- Fresh refit v2.1 controls: max absolute idle/correct pooled rate deviation from stored v2.1 = 0.000000 percentage points. Exact direction metrics are newly computed from fresh decisions; they cannot be inferred from the historical aggregate alone.
- No explicit idle predictions for class policies. Reported all-wrong-positive rates compare movement outputs, not overall accepted-label accuracy. EOG test is artificial coupling. No hardware or prospective cohort. Budgets do not guarantee future risk.

[Offline report](report.html) · [Aggregate JSON](metrics.json)
