# v1.3.0 sample-efficient EEG transfer

## Reproduce

Python 3.12, pinned numerical packages, CPU Torch 2.8.0:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.sample_efficient_benchmark --threads 3
python -m neuroai.sample_efficient_report
```

Add `--preloaded` when all 18 T/E files per dataset are in `data/bnci2a` and
`data/bnci2b`. Both originate from the [BNCI Horizon database](https://bnci-horizon-2020.eu/database/data-sets)
(2014-001, 2014-004). Their data are not covered by NeuroAI's MIT license.

## 2a fixed experiment

- Same 9 participant-held-out T/E folds, 250 Hz, 17 channels, 1.5-second windows,
  0.5-second stride, same quality screen and labeled E subset as v1.1/v1.2.
- Source: eight other users' six T task runs. Fit masked autoencoder only on
  their quality-valid descriptor windows (including unlabeled transitions).
  Per-band covariance tangent and relative power features, source-standardized.
  30% random descriptor masking, five fixed reconstruction epochs, 48-dimension
  encoder, learned embeddings appended to standardized original features.
- Target: first T task run, only signal-quality-valid windows for alignment;
  no cue or artifact annotations select reference windows. First run labels
  are used only in declared budgets. The 0-label condition still uses this
  target EEG reference.
- Budgets: 0 labels; earliest 2 or 4 eligible complete trials **per imagery
  class** (8 or 16 trials per person); all valid labeled windows in the first
  run. Each selected trial must contain both valid pre-cue idle and the
  corresponding motor-imagery state windows. Counts are actual total across
  nine folds. This is a controlled offline label budget, not a demonstrated
  reduction in recording duration, since each condition uses the same first-run
  alignment reference.
- Traditional control: aligned pooled source (0 labels) or aligned source
  ensemble + 50% local hierarchy (labeled budgets). Full and zero-label results
  reproduce the corresponding v1.1 baselines.
- Raw weighted and SSL weighted controls: direct multinomial logistic head with
  source-only scaling, equal per-class weights within each domain, target
  receives fixed 25% of total training weight in labeled budgets. SSL head uses
  raw descriptors plus masked encoder embedding. Fusion equally averages its
  five scores with the classical control. No E selection, fitting, or early stopping.
- Report mean participant BA, pooled accuracy/BA, recall and aggregate confusion
  matrix for all 16 fixed conditions. Overlapping windows are correlated.

## Separate 2b experiment

Use C3/Cz/C4 and one task-selected valid epoch per retained hand trial. Compare
2a T source-only to joint 2a T plus other eight 2b participants' T sessions,
with all task/artifact-selected target B T epochs fitting the target's reference.
A third condition adds the earliest four eligible target T trials for each
hand (eight labels per participant). Target B E is used only for evaluation.
This is a separate binary task with different montage and target reference.
It is not comparable to five-state BA or the v1.2 all-B-T label calibration.

## Limits

Both data sets were used historically. 2b is an additional joint-source
experiment, not a newly collected blind person cohort. The reference includes
task-segmented B T epochs, so it is not a fully blind calibration. All scores
are research classification only, not calibrated probabilities or commands.
No physical headset or new trigger validation. No raw EEG, private participant
models or traces are redistributed.

See [metrics.json](metrics.json) and [report.html](report.html).

## Results

| Target labels | Total trials | Total labeled windows | Traditional BA | Weighted raw BA | Weighted SSL BA | Fixed fusion BA |
|---|---:|---:|---:|---:|---:|---:|
| None | 0 | 0 | 31.30% | 34.48% | 34.36% | 33.48% |
| 2 trials/class | 72 | 374 | 34.66% | 36.58% | 36.37% | 37.76% |
| 4 trials/class | 144 | 736 | 37.64% | 38.02% | 38.17% | 39.80% |
| Full first run | 395 | 2,023 | 42.25% | 40.83% | 40.78% | 43.11% |

The zero-label and full-first-run classical baselines exactly reproduce v1.1 confusion matrices and BA. SSL embedding alone does not consistently beat raw weighted features; fusion improves the matched traditional controls for the two low-label budgets. The historical v1.2 one-run fusion 43.96% and reference-only neural 35.99% remain higher than the corresponding v1.3 best observations. v1.2 models were not rerun here.

Separate 2b task: 2,241 valid E trials; 72 target training labels total across the nine folds in the limited-label condition.

| Separate 2b method | Mean participant BA | Pooled accuracy |
|---|---:|---:|
| 2a T source only | 66.56% | 66.40% |
| 2a T + other 2b T users | 68.23% | 68.23% |
| Joint source + 4 labels/hand | 62.81% | 62.83% |

Joint source helps relative to A-only; aggressive fixed target weighting with only eight labels degrades binary transfer. No automatic method selection from E scores.
