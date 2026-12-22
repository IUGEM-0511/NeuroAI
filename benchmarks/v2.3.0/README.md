# NeuroAI v2.3.0 — Adaptive class risk allocation and causal evidence accumulation

**Offline research only; no device or safety guarantee.** Goal: recover correct movement classifications at comparable empirical risk, not maximize unqualified output rate. Keep the source experts and chronological personal training fixed across all variants.

## Reproduce

From project root with Python 3.12 / CPU Torch 2.8:
```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.adaptive_evidence_benchmark --workers 3
python -m neuroai.adaptive_evidence_report
```
Use `--preloaded` for the existing BNCI 2014-001 / BCI IV 2a MAT and PhysioNet EEG Motor Movement/Imagery rest EDF cache. See [v2.0 data protocol](../v2.0.0/README.md) and [v2.2 protocol](../v2.2.0/README.md). No EEG or individual model parameters committed.

## Chronological protocol

Nine held-person folds; other eight participants' T runs fit frozen source geometry, FBCSP and causal TCN experts. Held-person T1–3 fit personal heads; T4 trains mixtures and motor calibration; T5 selects class allocations, fusion, evidence history and gate; T6 audits the frozen family of nested tiers and chooses first passing tier or off. No changes on E. Disjoint external rest participants: S060–079 train, S080–083 mixture, S084–086 gate, S087–089 audit, S090–109 test. Same full E sessions and 40 rest recordings; 17 electrodes, 250 Hz, completed 1.5-s windows with 0.5-s stride, original, 10 µV white noise, mixed synthetic artifacts, measured EOG waveform artificially coupled into EEG. Unseen EOG condition is not naturally annotated artifact ground truth. No measured EMG or prospective cohort.

### Prespecified five variants

| Variant | Risk allocation | Evidence |
|---|---|---|
| Matched v2.2 | Uniform 4/16 each | Current window |
| Adaptive only | Gate-selected 2–10/16 per class, step 2, sum 16 | Current |
| Temporal only | Uniform 4/16 | Gate-selected 1–3 completed windows |
| Adaptive + temporal | Gate-selected 2–10/16 per class, step 2, sum 16 | Gate-selected 1–3 |
| Combined half-budget | Gate-selected 1–5/16 per class, step 1, sum 8 | Gate-selected 1–3 |

Fixed full joint audit caps from v2.2: 5% idle window, 10% idle trial, 0.5% rest window per recording/supported group, 8% wrong positive direction per other true movement class, 16% wrong-direction trial per other true movement class. A class share multiplies every cap; T5 selection at 80% of that share. Each class's gate candidates maximize its worst-condition recall, then mean, under allocated limits. Discrete allocation chooses among the candidate menu by worst-condition macro correct-active recall followed by mean and lower observed risks. The budget is per participant, not online; same share used for all risk types, and no unused budget reallocation after audit. This discrete search is not a global optimum of all composed gates; conflict suppression can decrease realized recall. Exact ties keep the first enumerated candidate/allocation, which can concentrate otherwise unused empirical budget. Half-budget is prespecified, not chosen after observing E.

### Causal evidence

History 1 is the original instantaneous evidence. History 2 or 3 pools completed contiguous windows using weight 1 − 0.75 × severity. Both activity and four-class motor scores are averaged. Require the same non-gross signal stratum throughout; a gap, recording boundary, gross shift or stratum transition resets history. Insufficient history has no positive activity score. Current motor votes count only if the current and pooled winners agree; current activity votes are unchanged. Pooled margin is recomputed. No future samples or labels; extra evidence may delay availability by up to two strides (1 s beyond the first completed window), and additional dwell may increase delay. Not measured real-world latency.

Class primary and two tighter nested fallback tiers follow v2.2. All allocation, history, thresholds and fusion choices are frozen before T6. The same audit records check the tiers, with fixed first-passing priority, no new search and no post-audit budget redistribution. Positive-label conflicts abstain. All methods output a movement class or abstention, no idle label. Equal risk **caps** do not imply equal actual E risk; report actual idle and wrong-direction rates, trial risks, precision and correct-active recall. Finite correlated windows, sparse calibration groups, same-record tier selection and absence of verified momentary intent prevent formal safety or statistical guarantees. No real hardware integration.

## Independent test results

9 participants; 12,132 quality-valid labeled E windows per condition; 40 held-out rest recordings, 43,164 model-window passes. CPU benchmark 387.4s. 210/210 local automated tests passed.

### Exact movement decision metrics

| Method | Original idle false / wrong / correct | White idle false / wrong / correct | Mixed idle false / wrong / correct | EOG idle false / wrong / correct |
|---|---:|---:|---:|---:|
| v2.2 matched | 0.04%/0.26%/2.11% | 0.04%/0.04%/0.26% | 0.04%/0.10%/0.27% | 0.04%/0.16%/0.88% |
| Adaptive allocation only | 0.28%/0.75%/3.55% | 0.68%/0.32%/0.64% | 0.36%/0.31%/0.83% | 0.12%/0.41%/1.32% |
| Temporal evidence only | 0.28%/0.41%/2.70% | 0.20%/0.18%/0.32% | 0.04%/0.10%/0.55% | 0.08%/0.14%/0.99% |
| Adaptive + temporal | 0.44%/0.61%/3.59% | 0.60%/0.37%/0.62% | 0.28%/0.30%/1.07% | 0.12%/0.21%/1.28% |
| Combined half-budget | 0.28%/0.41%/2.70% | 0.20%/0.18%/0.32% | 0.04%/0.10%/0.55% | 0.08%/0.14%/0.99% |

Idle false denominator: valid idle; wrong/correct denominator: valid active. Same label set for all methods.

| Method | Original positive precision | White positive precision | Mixed positive precision | EOG positive precision |
|---|---:|---:|---:|---:|
| v2.2 matched | 88.65% | 83.33% | 70.27% | 84.16% |
| Adaptive allocation only | 81.19% | 56.36% | 67.23% | 75.15% |
| Temporal evidence only | 84.97% | 58.49% | 82.81% | 86.36% |
| Adaptive + temporal | 83.13% | 54.05% | 74.10% | 84.25% |
| Combined half-budget | 84.97% | 58.49% | 82.81% | 86.36% |

| Method | Original clean-correct trial / wrong trial | White clean-correct / wrong | Mixed clean-correct / wrong | EOG clean-correct / wrong |
|---|---:|---:|---:|---:|
| v2.2 matched | 5.49%/0.93% | 0.84%/0.17% | 0.89%/0.42% | 2.70%/0.55% |
| Adaptive allocation only | 8.95%/2.32% | 1.98%/1.14% | 2.66%/1.18% | 3.93%/1.27% |
| Temporal evidence only | 6.38%/1.44% | 1.06%/0.59% | 1.52%/0.38% | 2.79%/0.51% |
| Adaptive + temporal | 8.45%/1.94% | 1.90%/1.14% | 2.83%/0.97% | 3.63%/0.68% |
| Combined half-budget | 6.38%/1.44% | 1.06%/0.59% | 1.52%/0.38% | 2.79%/0.51% |

| Method | Primary pairs /36 | Any-tier pairs /36 | History 1 / 2 / 3 chosen | Rest open / closed active counts |
|---|---:|---:|---:|---:|
| v2.2 matched | 9 | 34 | 36/0/0 | 0/0 |
| Adaptive allocation only | 14 | 36 | 36/0/0 | 0/0 |
| Temporal evidence only | 7 | 34 | 12/8/16 | 0/0 |
| Adaptive + temporal | 11 | 35 | 11/10/15 | 0/2 |
| Combined half-budget | 7 | 34 | 12/8/16 | 0/0 |

### Same-observed-risk comparison with matched v2.2

On mixed simulated artifacts, temporal-only and combined half-budget increased correct movement windows from 26 to 53 (+103.85%), with the same 1 idle false and 10 wrong-movement windows, one fewer wrong-direction trial (10 to 9), and clean-correct trials from 21 to 36. Positive precision rose from 70.27% to 82.81%. Rest active counts remained zero across 43,164 dependent model-window passes. This is a pooled, condition-specific empirical gain, not uniform safety: true-class wrong counts shifted (left 6→3, right 1→2, feet 1→5, tongue 2→0). The other three environments did not demonstrate the same-risk recall criterion. Full adaptive+temporal improved recall but increased error rates and produced two active rest windows; it is not a risk-neutral improvement. The half-budget and temporal-only variants returned identical aggregate E decision and trial results and rest output counts. Discrete budgets, sparse calibration and deterministic tie ordering can produce extreme allocations (half-budget allocated 1/16 to left/right/feet and 5/16 to tongue in all folds); no evidence that the exact allocation is universally optimal. These findings support further temporal evidence and class-specific risk preservation, not lowering thresholds using E outcomes.

- Adaptive allocation only: better correct-active recall with neither idle nor wrong-direction window rate higher in no condition; also neither trial risk higher in no condition; not demonstrated in Original, White 10 µV, Mixed simulated artifacts, EOG injection. Rest active counts no higher in both eye conditions: True. Descriptive comparison only.
- Temporal evidence only: better correct-active recall with neither idle nor wrong-direction window rate higher in Mixed simulated artifacts; also neither trial risk higher in Mixed simulated artifacts; not demonstrated in Original, White 10 µV, EOG injection. Rest active counts no higher in both eye conditions: True. Descriptive comparison only.
- Adaptive + temporal: better correct-active recall with neither idle nor wrong-direction window rate higher in no condition; also neither trial risk higher in no condition; not demonstrated in Original, White 10 µV, Mixed simulated artifacts, EOG injection. Rest active counts no higher in both eye conditions: False. Descriptive comparison only.
- Combined half-budget: better correct-active recall with neither idle nor wrong-direction window rate higher in Mixed simulated artifacts; also neither trial risk higher in Mixed simulated artifacts; not demonstrated in Original, White 10 µV, EOG injection. Rest active counts no higher in both eye conditions: True. Descriptive comparison only.
- Historical refit confusion-matrix absolute count differences by condition: {'0': 0, '10': 0, 'mixed': 0, 'eog': 0}; exact trial matches: {'0': True, '10': True, 'mixed': True, 'eog': True}; exact rest matches: {'eyes_open': True, 'eyes_closed': True}.
- Equal budget caps do not imply equal realized independent-test risk. No E tuning, no statistical safety guarantee. All five variants prespecified; no post-test deployment selection. Full allocation histograms and exact class counts in aggregate JSON/report. Same cohort; synthetic stress, no measured natural EOG/EMG artifact ground truth or real hardware.

[Offline report](report.html) · [Aggregate JSON](metrics.json)
