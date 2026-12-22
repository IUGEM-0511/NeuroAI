# NeuroAI v2.4.0 — Category risk protection & independent evidence verification

**Offline research only; no device or safety guarantee.** Improve correct-positive
recovery without concealing increased errors in any true or emitted movement
category.

## Reproduce

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.protected_evidence_benchmark --workers 3
python -m neuroai.protected_evidence_report
python -m unittest discover -s tests -v
```

Use `--preloaded` with the complete BNCI 2014-001 / BCI IV 2a MAT and
PhysioNet EEG Motor Movement/Imagery rest EDF cache. See the [v2.3 data and
controls](../v2.3.0/README.md).

## Protocol frozen before E

Nine held-person folds. Other 8 participants' T runs fit geometry, FBCSP and
causal TCN source experts; target T1–3 fit personal heads; T4 mixtures and
motor calibration; T5 gate selection; T6 independent audit. Rest participants
S060–079 train, S080–083 mixture, S084–086 gate, S087–089 audit, S090–109
test (both eyes). All variants share the models, source seed, chronological
1.5-s windows at 0.5-s stride, 17 electrodes, 250 Hz. Test E: original,
10 µV white, mixed simulated artifacts, measured EOG waveform artificially
coupled. Same participants and E sessions as v2.3, not a new prospective
cohort. No threshold/variant selection on E.

### Prespecified methods

| Method | Base | Recovery proposal | Verification |
|---|---|---|---|
| matched v2.2 | uniform instantaneous | none | baseline frozen tier audit |
| v2.3 temporal | uniform 1–3-window history | none | baseline frozen tier audit |
| risk-only | matched v2.2 | one of 3 existing fusions, 1–3 windows | no separate expert |
| held expert | matched v2.2 | mean of two experts, 1–3 windows | third expert omitted from proposer, current window |
| separated | matched v2.2 | geometry or FBCSP, 1–3 windows | other spatial expert at lag history + 2 full strides |

Each emitted-class candidate must have **zero observed false positives**
on *every* quality-valid known negative task window (idle or any other
movement class, including sparse strata), and every valid rest window.
This is a zero incremental-error allowance, not an estimate of zero risk.
T5 ranks candidates by worst-condition newly correct recall when baseline
primary gates are silent, then mean, total correct, shorter history/dwell
and higher thresholds on ties. T5 grid: activity .50/.65/.80/.90/.95/.98,
confidence .40/.50/.65/.80/.90, margin 0/.10, severity slope .10, dwell 1/2,
1–3 completed windows. Shift requires support. Two nested stricter tiers
are frozen as in v2.2; T6 first passing tier or off, zero negatives again
and at least one correct candidate, shift support again. Same audit set
evaluates prespecified tiers. No new selection after audit.

Verifier requires its own activity score at least .5, same winning motor
class and class score at least .4. It is excluded from the proposer; the
separated variant's verifier window ends at/before the start of the
earliest **current pooled** proposal window. Earlier proposal dwell
checks may overlap; the scores remain correlated and the spatial models
share training subjects. This is structural separation, not statistical
independence. Full chronology must be continuous with same non-gross
stratum from verifier to current window. No future samples. Lag 3–5 strides
means 1.5–2.5 s additional evidence history, not measured device latency.

At inference, baseline positive labels and baseline conflicts are immutable.
Only windows with zero approved baseline class proposals may be recovered.
Multiple recovery proposals abstain. Zero negative candidate windows on
gate and audit implies zero incremental labeled false positives and trials
on those samples, irrespective of the baseline's audit outcome. The candidate
rule is intentionally stricter than measuring only additions. Unlabeled
task intervals are not known negatives. New test errors remain possible.
Gross shift is disallowed. No actual motion, verified momentary intent,
medical validation, new cohort, or guarantee. Report both actual true-class
wrong-direction errors and false positives by emitted class (includes idle),
plus pooled trial and external-rest outcomes. Report actual independent E
results even when class protection does not transfer.

## Independent test results

9 participants, 12,132 labeled windows per condition, 40 external rest recordings and 43,164 model-window passes. CPU benchmark 408.1 s; 229/229 regression tests passed.

| Method | Original idle false / wrong / correct | White idle false / wrong / correct | Mixed idle false / wrong / correct | EOG idle false / wrong / correct |
|---|---:|---:|---:|---:|
| v2.2 matched | 0.04%/0.26%/2.11% | 0.04%/0.04%/0.26% | 0.04%/0.10%/0.27% | 0.04%/0.16%/0.88% |
| v2.3 temporal | 0.28%/0.41%/2.70% | 0.20%/0.18%/0.32% | 0.04%/0.10%/0.55% | 0.08%/0.14%/0.99% |
| Zero-negative rescue (no separate verifier) | 0.20%/0.40%/3.86% | 0.08%/0.07%/0.40% | 0.08%/0.11%/0.42% | 0.08%/0.19%/1.49% |
| Separate expert rescue | 0.12%/0.45%/3.44% | 0.04%/0.07%/0.42% | 0.20%/0.20%/0.70% | 0.04%/0.26%/1.33% |
| Separated spatial/time rescue | 0.08%/0.33%/2.74% | 0.12%/0.09%/0.42% | 0.04%/0.12%/0.46% | 0.04%/0.16%/1.01% |

Idle false denominator: valid idle; wrong and correct: valid active.

- **Zero-negative rescue (no separate verifier):** strict task improvement (more correct windows, neither idle false nor any true-class wrong nor emitted-class false nor pooled false/wrong trial counts increase) in no condition. Rest active counts no higher in both eye conditions: True. Approved participant-class pairs: 13/36.
- **Separate expert rescue:** strict task improvement (more correct windows, neither idle false nor any true-class wrong nor emitted-class false nor pooled false/wrong trial counts increase) in no condition. Rest active counts no higher in both eye conditions: True. Approved participant-class pairs: 11/36.
- **Separated spatial/time rescue:** strict task improvement (more correct windows, neither idle false nor any true-class wrong nor emitted-class false nor pooled false/wrong trial counts increase) in Recorded EOG waveform injection. Rest active counts no higher in both eye conditions: True. Approved participant-class pairs: 9/36.

The matched_v22 and temporal_only controls reproduced the entire confusion matrices of v2.3.0. These comparisons are descriptive, not independent confidence intervals or evidence of future safety.


The separated spatial/time verifier achieved a strict improvement under EOG injection: 85 to 97 correct windows (+14.1%), 64 to 73 clean-correct trials, unchanged 1 idle false and 15 wrong-direction windows, unchanged wrong counts for all four true and emitted classes, and zero positives on all held-out rest records. No strict class-protected recall improvement was demonstrated in the other three E conditions. All recovery methods added some E errors in those conditions despite zero observed candidate negatives in T5/T6.

### Exact true-class and emitted-class deltas vs matched v2.2

| Condition | Method | Extra correct | Extra idle | Wrong delta by true L/R/F/T | False delta by emitted L/R/F/T | Extra idle false trials | Extra wrong trials |
|---|---|---:|---:|---|---|---:|---:|
| Original | v2.3 temporal | 57 | 6 | 5 / 3 / 3 / 3 | 4 / 5 / 2 / 9 | 6 | 12 |
| Original | Zero-negative rescue (no separate verifier) | 168 | 4 | 2 / 2 / 3 / 6 | 4 / 5 / 5 / 3 | 4 | 12 |
| Original | Separate expert rescue | 128 | 2 | 5 / 4 / 1 / 8 | 2 / 3 / 13 / 2 | 2 | 15 |
| Original | Separated spatial/time rescue | 61 | 1 | 1 / 3 / 3 / 0 | 4 / 1 / 0 / 3 | 1 | 6 |
| White 10 µV | v2.3 temporal | 6 | 4 | -1 / 5 / 4 / 5 | 13 / -1 / 3 / 2 | 4 | 10 |
| White 10 µV | Zero-negative rescue (no separate verifier) | 13 | 1 | 0 / 2 / 0 / 1 | 4 / 0 / 0 / 0 | 1 | 3 |
| White 10 µV | Separate expert rescue | 15 | 0 | 1 / 0 / 1 / 1 | 0 / 1 / 1 / 1 | 0 | 3 |
| White 10 µV | Separated spatial/time rescue | 15 | 2 | 1 / 1 / 2 / 1 | 4 / 3 / 0 / 0 | 2 | 5 |
| Mixed simulated artifacts | v2.3 temporal | 27 | 0 | -3 / 1 / 4 / -2 | 6 / -6 / -1 / 1 | 0 | -1 |
| Mixed simulated artifacts | Zero-negative rescue (no separate verifier) | 14 | 1 | 0 / 0 / 1 / 0 | 1 / 1 / 0 / 0 | 1 | 1 |
| Mixed simulated artifacts | Separate expert rescue | 41 | 4 | 2 / 0 / 6 / 1 | 0 / 3 / 3 / 7 | 4 | 5 |
| Mixed simulated artifacts | Separated spatial/time rescue | 18 | 0 | 0 / 1 / 1 / 0 | 1 / 0 / 0 / 1 | 0 | 2 |
| Recorded EOG waveform injection | v2.3 temporal | 10 | 1 | -1 / -2 / 3 / -2 | 2 / 1 / -4 / 0 | 1 | -1 |
| Recorded EOG waveform injection | Zero-negative rescue (no separate verifier) | 58 | 1 | 0 / 1 / 1 / 1 | 1 / 0 / 2 / 1 | 1 | 3 |
| Recorded EOG waveform injection | Separate expert rescue | 43 | 0 | 3 / 1 / 2 / 4 | 0 / 3 / 6 / 1 | 0 | 9 |
| Recorded EOG waveform injection | Separated spatial/time rescue | 12 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 | 0 |

### External rest

| Method | Open false positive windows | Closed false positive windows |
|---|---:|---:|
| v2.2 matched | 0 | 0 |
| v2.3 temporal | 0 | 0 |
| Zero-negative rescue (no separate verifier) | 0 | 0 |
| Separate expert rescue | 0 | 0 |
| Separated spatial/time rescue | 0 | 0 |

[Exact metrics](metrics.json) · [Offline report](report.html)
