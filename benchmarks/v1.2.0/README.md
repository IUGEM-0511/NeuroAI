# v1.2.0 neural cross-person transfer

## Reproduce

Python 3.12, pinned benchmark dependencies, CPU Torch 2.8.0:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.neural_transfer_benchmark --threads 3
python -m neuroai.neural_transfer_report
```

Add `--preloaded` with all 18 T/E files per dataset under `data/bnci2a` and
`data/bnci2b`. Dataset origin: [BNCI Horizon database](https://bnci-horizon-2020.eu/database/data-sets)
(2014-001, 2014-004). Datasets are not redistributed under NeuroAI's MIT license.

## Fixed methods and protocol

- **2a:** same 9 held-out-person folds, 17 channels at 250 Hz, 1.5-second
  windows, 0.5-second stride, same quality and scoring masks as v1.1.
- Eight other T sessions supply labeled source training. First target T task
  run supplies an unlabeled reference using all signal-quality-valid windows;
  task labels and expert artifact flags are not used in the reference.
  Target labels (when used) are limited to the first T run.
- Neural preprocessing: common-average referencing, window-local 4–30 Hz
  filtering, 125 Hz resampling, per-window RMS normalization, and 10% shrinkage
  of the mean reference covariance for spatial whitening.
- EEGNet-inspired learned temporal and depthwise spatial convolutions,
  log-variance pooling across the whole window and halves, five-class softmax.
  Class-balanced training for 12 fixed source epochs; 8 fixed fine-tuning epochs.
  Both seeds and learning rates fixed; no E validation or early stopping.
- Reproduce v1.1 aligned pool (unlabeled) and aligned ensemble + personal
  (one labeled run); test neural alone and fixed 50/50 classical–neural score
  fusion in each corresponding regime. All methods are defined before E scoring.
- **2b:** separate, two-class, three common electrodes C3/Cz/C4, train on all
  2a T hand-trial epochs, then calibrate a 2b target using its T task-selected
  eligible epochs, evaluate only on its E session. Reference-only mode does
  not fit target labels but its calibration epochs use task/artifact annotations;
  it is not a fully blind unlabeled collection. Labeled adaptation uses **all**
  2b T eligible epochs (not one run). No 2b E fitting; no comparison to 5-class BA.
- Report mean participant-balanced accuracy, pooled accuracy/BA, confusion
  matrices, and per-class recall. All metrics aggregate; no subject parameters
  or raw EEG are saved publicly.

## Interpretation

Both datasets have been used historically during NeuroAI development; 2b is an
additional cross-dataset task, not a newly acquired blind cohort. Overlapping 2a
windows are correlated. The best observed method is exploratory, not independent
model selection. No physical headset or new command-trigger validation; existing
conservative command mode remains unchanged. Scores are classification-only.

See [metrics.json](metrics.json) and [report.html](report.html).

## Results

| Method | Target calibration | Mean participant BA | Pooled accuracy |
|---|---|---:|---:|
| v1.1 aligned pool | One unlabeled run | 31.30% | 31.63% |
| v1.1 aligned ensemble + personal | One labeled run | 42.25% | 42.72% |
| Neural source + reference | One unlabeled run | 35.99% | 36.14% |
| Neural fine-tuned | One labeled run | 38.73% | 38.83% |
| Classical + neural reference | One unlabeled run | 35.01% | 35.31% |
| Classical + neural personalized | One labeled run | 43.96% | 44.21% |

Both v1.1 baselines match their earlier aggregate confusion matrices and BA exactly. The standalone fine-tuned neural model is weaker than the classical one-run baseline; fixed fusion improves the observed one-run score.

Separate 2b evaluation: 2,241 retained E trials of 2,840 annotated, with 1,163 2a source trials and 3,026 B T calibration trials.

| Separate 2b method | Mean participant BA | Pooled accuracy |
|---|---:|---:|
| 2a source + B T task-selected reference | 66.26% | 66.18% |
| 2a source + all B T labeled fine-tuning | 68.14% | 68.14% |
