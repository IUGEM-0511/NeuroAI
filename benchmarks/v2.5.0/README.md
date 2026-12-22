# NeuroAI v2.5.0 — Independent error detection & category-level empirical net gain

**Offline research only. No clinical, hardware, safety or prospective risk guarantee.**
Objective: recover valuable cued motor-imagery labels while protecting exact
direction-specific error counts, not just aggregate error rate.

## Reproduce

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.trust_gain_benchmark --workers 3
python -m neuroai.trust_gain_report
python -m unittest discover -s tests -v
```

Use `--preloaded` only if all BNCI 2014-001 / BCI IV 2a MAT and PhysioNet
EEG Motor Movement/Imagery rest EDF recordings are present. See [v2.4 protocol](../v2.4.0/README.md).

## Training and audit separation

- Nine held-person folds, same expert source seeds, other eight people's T
  runs fit source geometry, FBCSP and causal TCN experts. Held person's
  T1–3 train personal activity/motor heads.
- T4 and mixture-rest calibrate the previous mixtures. A *separate*
  class-conditional correctness detector trained on **raw uncalibrated**
  frozen head scores from these same T4/mixture-rest records does not
  consume the T4 mixture weights or calibrated motor probabilities.
  T4 is out of sample for the personal heads, not an entirely separate
  cohort; the detector is independently fitted, not statistically
  independent of EEG evidence or the original classifier.
- T5 and gate-rest choose the v2.4 primary family and freeze new trust
  rule candidates. T6 and audit-rest audit v2.4 reference and first
  passing precommitted trust candidate per class. T5 compares with the
  gate primary reference; T6 compares with the actual audit-approved
  reference. No E-based fitting, threshold/variant selection or refit.
- Rest splits disjoint by person: train S060–079, mixture S080–083, gate
  S084–086, audit S087–089, test S090–109 with eyes open and closed.
- 17 electrodes, 250 Hz, 1.5-s completed windows with 0.5-s stride. E
  conditions original, 10 µV white noise, mixed synthetic artifacts and
  recorded EOG waveform artificially injected. Same E cohort reused
  across releases, not a new prospective sample.

## Error detector

Four class-specific binary logistic regressions with L2 regularization
(C=.25, class-balanced weights, standardized input), target whether the
candidate class is the cued true label; rest negatives use y=0. Train on
quality-valid non-gross windows with nonnegative task labels and one row
per three full timeline strides. If fewer than 8 positive or negative
training samples exist, no fitted model for that class. Features include
each expert's raw activity score, two raw motor scores for candidate,
margins against other candidates, joint activity/motor score, reference
deviation severity, stratum, and prior two-window joint-score averages
with missing-history indicator/change. Causal full chronology; same
non-gross stratum only, no crossing invalid or record boundaries. No
labels, class cues, or future samples at inference. The balanced binary
scores are *ranking scores*, not calibrated correctness probabilities or
measurements of intent. Report AUROC and average precision on the actual
reference positive predictions in E; positive class is correct output.

## Three prespecified trust policies

| Method | Baseline | Veto baseline output | Restore rejected window |
|---|---|---|---|
| meta_veto | v2.4 separated | score below threshold | no |
| meta_additive | v2.4 separated | no | top candidate score and expert support |
| meta_net | v2.4 separated | score below threshold | top candidate score and expert support |

All five v2.4 methods are freshly refit; the reference is the separated
spatial/time verifier (selected for its previous class-protected EOG
result, not a claim of prospective superiority). An approved reference
positive cannot be relabeled; it can remain or be vetoed. A conflict
stays abstained. Only previously unoccupied windows can be rescued and
only the detector's highest-scoring class. Active expert agreeing with
candidate: raw activity ≥.5 and class winner of mean raw motor scores.
Require ≥1 or ≥2 supporting experts, non-gross stratum, supported shift
for shifted windows. Grid veto thresholds 0/.1/.2/.3/.4/.5/.6/.7/.8/.9/.95/.98;
rescue thresholds .05/.1/.2/.3/.4/.5/.6/.7/.8/.9/.95/.98/.995 or off.
Gate masks deduplicated with priority for lower veto, stricter rescue
and greater support on exact same output mask. Select at most three
gate-ranked distinct masks per emitted class. Rank by worst-condition
correct gain, total correct gain, error reduction, fewer removed correct
and added negative windows; tie-break thresholds deterministically.
T6 first passing or unchanged reference; same audit set checks all
frozen alternatives, not a statistical risk bound.

## Empirical category risk constraints

For every candidate emitted class and every other true class including
idle, independently at T5 and T6:

1. No additional wrong output counts in each noise condition and
   each supported signal quality stratum (including sparse nonempty cells).
2. No new wrong *trial identity* for each true/emitted pair. Because idle
   and active can share a trial, this is checked separately by true class,
   not merely by trial ID across all errors. No new pooled wrong trial can
   be created on these samples.
3. No greater rest positive counts per recording and non-gross stratum.
4. Correct-window count per condition must not decline, with some correct
   gain or negative reduction overall to approve a nontrivial change.

These checks compose across classes since every originally rejected
window has only one proposed class, and originally occupied windows
can never be changed to another class. Counts use identical denominators
and finite labeled samples; unlabeled intervals are not known negatives.
Rest test is separately checked. E may violate these empirical conditions
even if the T5/T6 checks pass. Net gain may remove correct and incorrect
classifications and add new positives; report all four counts separately.
Strict E task improvement requires more correct positives and no increase
in *any* exact wrong pair, wrong pair trial count, pooled idle or wrong
trial counts; report external-rest counts separately and number of
individual folds satisfying the task criterion. Aggregate E counts can
still conceal participant-level differences. No actual motion, verified
momentary intent, prospective cohort, medical validation or device safety.

## Independent test results

9 participants, 12,132 labeled windows per condition, 40 external rest recordings and 43,164 correlated model-window passes. CPU benchmark 401.6 s; 252/252 regression tests passed.

| Method | Original idle false / wrong / correct | White idle false / wrong / correct | Mixed idle false / wrong / correct | EOG idle false / wrong / correct |
|---|---:|---:|---:|---:|
| Separated spatial/time rescue | 0.08%/0.33%/2.74% | 0.12%/0.09%/0.42% | 0.04%/0.12%/0.46% | 0.04%/0.16%/1.01% |
| Trust veto only | 0.08%/0.33%/2.74% | 0.12%/0.09%/0.42% | 0.04%/0.12%/0.46% | 0.04%/0.16%/1.01% |
| Trust additive recovery | 0.08%/0.34%/2.79% | 0.16%/0.11%/0.48% | 0.04%/0.14%/0.49% | 0.04%/0.18%/1.02% |
| Trust net gain | 0.08%/0.34%/2.79% | 0.16%/0.11%/0.48% | 0.04%/0.14%/0.49% | 0.04%/0.18%/1.02% |

Idle false denominator: valid idle; wrong and correct: valid active.

- **Trust veto only:** strict task improvement (more correct windows, no exact wrong-pair window/trial or pooled false/wrong trial count increase) in no condition. Each rest emitted-class count no higher in both eye conditions: True. Audit-approved participant-class pairs: 0/36.
- **Trust additive recovery:** strict task improvement (more correct windows, no exact wrong-pair window/trial or pooled false/wrong trial count increase) in no condition. Each rest emitted-class count no higher in both eye conditions: True. Audit-approved participant-class pairs: 1/36.
- **Trust net gain:** strict task improvement (more correct windows, no exact wrong-pair window/trial or pooled false/wrong trial count increase) in no condition. Each rest emitted-class count no higher in both eye conditions: True. Audit-approved participant-class pairs: 1/36.

All five fresh v2.4 controls reproduced their historical entire confusion matrices and task-trial outcomes. The E diagnostics are descriptive, not confidence bounds or proof of prospective safety. Gates were not selected using E.


The correctness detector ranked reference positives with AUROC 0.7625–0.9266 across the four E conditions, but only one of 36 participant/class pairs received audit approval in each recovery arm (the same pair). The veto-only arm stayed unchanged. Additive and net-gain arms produced identical E outcomes: +4/+6/+3/+1 correct windows and +1/+3/+1/+2 negative windows (idle plus wrong direction) in original/white/mixed/EOG, respectively. Every new erroneous output was right-hand; all arms retained zero external-rest positives. No strict risk-preserving net-gain improvement was demonstrated. Retain v2.4 as the research reference; v2.5 is an offline experimental method, not a recommended replacement or a safety guarantee.

### Trust ranking on reference positives

| Condition | Reference positives | Correct | AUROC | Average precision |
|---|---:|---:|---:|---:|
| Original | 298 | 264 | 0.8124 | 0.9703 |
| White 10 µV | 52 | 40 | 0.7625 | 0.9215 |
| Mixed simulated artifacts | 57 | 44 | 0.9266 | 0.9782 |
| Recorded EOG waveform injection | 113 | 97 | 0.7738 | 0.9528 |

AUROC measures correct-vs-incorrect ranking, not calibrated probabilities.

### Removal and recovery counts

| Condition | Method | Removed correct | Removed wrong/idle | Added correct | Added wrong/idle | Net correct | Extra idle/wrong trials | Strict folds / 9 |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Original | Trust veto only | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 |
| Original | Trust additive recovery | 0 | 0 | 4 | 1 | 4 | 0 / 1 | 0 |
| Original | Trust net gain | 0 | 0 | 4 | 1 | 4 | 0 / 1 | 0 |
| White 10 µV | Trust veto only | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 |
| White 10 µV | Trust additive recovery | 0 | 0 | 6 | 3 | 6 | 1 / 1 | 0 |
| White 10 µV | Trust net gain | 0 | 0 | 6 | 3 | 6 | 1 / 1 | 0 |
| Mixed simulated artifacts | Trust veto only | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 |
| Mixed simulated artifacts | Trust additive recovery | 0 | 0 | 3 | 1 | 3 | 0 / 1 | 0 |
| Mixed simulated artifacts | Trust net gain | 0 | 0 | 3 | 1 | 3 | 0 / 1 | 0 |
| Recorded EOG waveform injection | Trust veto only | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 |
| Recorded EOG waveform injection | Trust additive recovery | 0 | 0 | 1 | 2 | 1 | 0 / 2 | 0 |
| Recorded EOG waveform injection | Trust net gain | 0 | 0 | 1 | 2 | 1 | 0 / 2 | 0 |

### External rest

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

Exact true/emitted error pair matrices and trial deltas for all conditions: [Metrics](metrics.json) · [Offline report](report.html).
