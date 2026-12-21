# NeuroAI v2.1.0 — Risk-constrained expert fusion and personal adaptation

**Research only.** Seek higher correct-active recall subject to empirical false-activity limits. Do not trade away the risk check for an improved accuracy number. This experiment is a model-classification replay, not a physical or virtual-command deployment.

## Reproduce

From the project root with Python 3.12 and CPU Torch 2.8:
```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.risk_fusion_benchmark --workers 3
python -m neuroai.risk_fusion_report
```

The program uses cached BNCI 2014-001 (BCI Competition IV 2a) MAT files and PhysioNet EEG Motor Movement/Imagery rest EDF recordings; use `--preloaded` when complete. See [v2.0 protocol](../v2.0.0/README.md) for source links, preprocessing and EOG protocol. No EEG, individual profiles, learned personal weight files, or private trial records are committed.

## Chronological split (nine held-person folds)

- Eight other participants' T sessions: learn source FBCSP and causal TCN; aligned geometry is the third expert. All three separate activity and active-only motor predictions. Same source epochs/seeds as v2.0.
- Held participant T run 1: signal reference and guard, plus either one run or runs 1–3 for personal supervised heads. Perturbation copies are used only in their own chronological split.
- T run 4: learn fixed/quality-conditioned fusion and per-expert motor mixing and temperatures; T run 5: select policy using separate records; T run 6: independently audit the frozen policy. No refit after audit. More label collection than v2.0, so comparisons across versions do **not** isolate algorithm change.
- Disjoint PhysioNet participants: S060–079 training, S080–083 mixture, S084–086 policy, S087–089 audit, S090–109 evaluation. Both eyes-open and eyes-closed rest. Same 40 independent rest recordings replayed across nine models.
- Target E session: full chronological task replay across all nine held participants under original, 10 µV white noise, mixed synthetic artifacts and measured EOG waveform artificially mixed into EEG. Same evaluation windows and perturbation seeds as v2.0. Quality-valid windows scored separately from original window coverage. Cue-defined idle/task labels are proxies, not verified mental intent. No measured EMG or naturally annotated artifact ground truth.

## Decision and evaluation

Choose among equal, learned fixed, and continuous quality-dependent fusion, activity threshold, motor confidence, severity slope, optional two-expert activity/motor votes, top-two margin and one/two consecutive same-class windows. Optimize worst-condition correct-active fraction, then mean, under worst observed supported group idle-window budget 5% (tight 2.5%), idle trial any-false budget 10% (tight 5%), and external rest per-recording/group budget 0.5%. Selection uses 80% of these limits; audit checks full limits on disjoint records. Gross shift always rejected; ordinary shifted output requires support at both selection and audit. If audit fails, veto all active classifications for that model; do not search again. Missing audit also defaults to veto. These are empirical guardrails, not statistical or safety guarantees; overlapping windows and repeated recordings are dependent. The three-run pre-audit variant is an explicit diagnostic, never an eligible policy.

Report five-class forced mean-person balanced accuracy, correct-active and idle-as-active proportions among corresponding quality-valid labeled windows, coverage among all original windows, and separate trial counts: an idle trial with any falsely active window; an active trial with at least one correctly classified window. Trial denominators are original labeled trials, including quality-rejected windows. Active trial detection is not the same as correct classification of the entire trial. Rest active fraction uses all timeline windows; count contiguous same-class active bouts and recordings with any active output, not commands. Historical metrics are copied verbatim without fresh refit; no new prospective cohort. Independent E may exceed the budget despite audit passing.

## Results — full independent E and real rest

Nine participants, 12,132 quality-valid original labeled windows per condition; 40 rest recordings (43,164 model-window passes across nine folds). Full CPU experiment 462.5s. All 179 automated tests passed locally.

| Method | Original BA | White 10 µV BA | Mixed BA | EOG BA |
|---|---:|---:|---:|---:|
| v1.9 consistency + dynamic | 40.00% | 29.73% | 31.78% | — |
| v2.0 fixed fusion | 41.82% | 31.86% | 35.57% | 35.75% |
| v2.0 quality fusion | 41.72% | 32.05% | 35.52% | 35.45% |
| v2.0 quality + dynamic | 41.72% | 32.05% | 35.52% | 35.45% |
| v2.1 one-run risk | 44.37% | 31.25% | 35.61% | 35.40% |
| v2.1 three-run quality only | 46.47% | 31.60% | 37.18% | 36.94% |
| v2.1 three-run risk | 46.30% | 31.60% | 37.14% | 36.75% |
| v2.1 three-run tight | 46.12% | 32.17% | 36.90% | 36.32% |
| v2.1 pre-audit diagnostic | 46.30% | 31.60% | 37.14% | 36.75% |

| Method | Original idle false / correct active | White idle false / correct active | Mixed idle false / correct active | EOG idle false / correct active |
|---|---:|---:|---:|---:|
| v1.9 consistency + dynamic | 1.47%/5.23% | 2.11%/2.06% | 1.31%/1.75% | — |
| v2.0 fixed fusion | 1.43%/8.86% | 7.20%/7.03% | 2.78%/6.04% | 0.52%/3.86% |
| v2.0 quality fusion | 1.19%/6.56% | 5.81%/5.17% | 2.70%/4.82% | 0.52%/2.67% |
| v2.0 quality + dynamic | 2.59%/11.01% | 6.68%/6.14% | 3.90%/6.17% | 1.07%/5.65% |
| v2.1 one-run risk | 0.95%/5.11% | 1.79%/1.89% | 0.84%/2.05% | 0.52%/2.54% |
| v2.1 three-run quality only | 0.99%/7.86% | 1.87%/2.22% | 0.84%/2.80% | 0.32%/3.35% |
| v2.1 three-run risk | 0.60%/4.85% | 1.55%/1.16% | 1.03%/1.71% | 0.16%/1.10% |
| v2.1 three-run tight | 0.56%/6.61% | 0.88%/1.60% | 0.40%/1.99% | 0.16%/1.81% |
| v2.1 pre-audit diagnostic | 1.07%/9.80% | 2.90%/3.30% | 1.67%/4.43% | 0.36%/4.03% |

| New policy | Audited folds | Worst selection idle | Worst selection rest | Worst pre-veto audit idle | Worst pre-veto audit rest | White idle trial any false | White active trial any correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2.1 one-run risk | 7/9 | 2.94% | 0.0000% | 18.00% | 0.8333% | 1.86% | 5.74% |
| v2.1 three-run quality only | 8/9 | 2.50% | 0.0000% | 7.14% | 0.0000% | 1.94% | 6.12% |
| v2.1 three-run risk | 6/9 | 2.56% | 0.0000% | 7.14% | 0.8696% | 1.65% | 3.84% |
| v2.1 three-run tight | 8/9 | 0.00% | 0.0000% | 7.14% | 0.0000% | 0.93% | 4.77% |
| v2.1 pre-audit diagnostic | bypassed/9 | 2.56% | 0.0000% | 7.14% | 0.8696% | 3.04% | 9.38% |

| Method | Eyes-open active / all | Eyes-closed active / all |
|---|---:|---:|
| v1.9 consistency + dynamic | 0.1575% | 0.1158% |
| v2.0 fixed fusion | 0.0510% | 0.0741% |
| v2.0 quality fusion | 0.0463% | 0.0556% |
| v2.0 quality + dynamic | 0.0695% | 0.0602% |
| v2.1 one-run risk | 0.0000% | 0.0185% |
| v2.1 three-run quality only | 0.0232% | 0.0278% |
| v2.1 three-run risk | 0.0000% | 0.0000% |
| v2.1 three-run tight | 0.0000% | 0.0000% |
| v2.1 pre-audit diagnostic | 0.0046% | 0.0093% |

### Interpretation and limitations

The strict policy reduced white-noise idle false activity from 5.81% (v2.0 quality fusion) to 0.88%, but correct-active fraction fell from 5.17% to 1.60%. Both strict and joint audited variants had zero active classifications in this finite rest test (43,164 repeated model-window passes), not zero real-world risk. Three-run quality-only achieved 46.47% original forced balanced accuracy (41.72% baseline) and improved correct-active output from 6.56% to 7.86% on original and 2.67% to 3.35% on EOG injection while reducing idle false output. Yet total accepted errors increased on both conditions (original 9.36% to 13.44%, EOG 14.85% to 21.56% of original windows). Thus no policy demonstrated the full goal of higher correct-active recall without raising any error risk across all conditions. Audit-vetoed folds expose a genuine recall cost (white-noise joint risk 3.30% before veto vs 1.16% after) and may not be bypassed to inflate results.

- v2.1 one-run risk versus historical v2.0 quality fusion: lower/equal idle false rate and improved correct-active rate in no condition; higher idle false rate in no condition; lower/equal idle false without higher recall in Original, White 10 µV, Mixed simulated artifacts, Recorded EOG injection.
- v2.1 three-run quality only versus historical v2.0 quality fusion: lower/equal idle false rate and improved correct-active rate in Original, Recorded EOG injection; higher idle false rate in no condition; lower/equal idle false without higher recall in White 10 µV, Mixed simulated artifacts.
- v2.1 three-run risk versus historical v2.0 quality fusion: lower/equal idle false rate and improved correct-active rate in no condition; higher idle false rate in no condition; lower/equal idle false without higher recall in Original, White 10 µV, Mixed simulated artifacts, Recorded EOG injection.
- v2.1 three-run tight versus historical v2.0 quality fusion: lower/equal idle false rate and improved correct-active rate in Original; higher idle false rate in no condition; lower/equal idle false without higher recall in White 10 µV, Mixed simulated artifacts, Recorded EOG injection.
- Audit is a veto, not a safety guarantee. Selection directly constrains idle/rest false activity, not wrong-direction active labels. The report adds exact all-original accepted error fraction and a conservative wrong-motor upper bound (incorrect accepted labels on active windows, including incorrect idle). Exact directional error is not separately identified by aggregate results.
- Pre-audit diagnostic ignores the veto and is not eligible. Do not deploy it to improve recall. No E-dependent policy selection; no prospective participant cohort; historical methods used less personal calibration data.
- All reported classification results are cue-label proxies. No physical commands, measured hardware latency or clinical validation.

[Offline HTML report](report.html) · [Aggregate JSON metrics](metrics.json)
