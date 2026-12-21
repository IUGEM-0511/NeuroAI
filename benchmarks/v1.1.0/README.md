# v1.1.0 — cross-participant transfer

## Reproduce

Use Python 3.12 and the pinned benchmark dependencies. The experiment is CPU-only.
From the repository root:

```bash
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.transfer_benchmark --workers 2
python -m neuroai.transfer_report
```

Add `--preloaded` if all 18 BNCI 2014-001 T/E files are in `data/bnci2a`.
The dataset comes from the [BNCI Horizon database](https://bnci-horizon-2020.eu/database/data-sets)
(BCI Competition IV 2a). The dataset is not redistributed under our MIT license.
The manual GitHub workflow runs the same benchmark and uploads aggregate outputs only.

## Protocol

- Nine held-person-out folds. Fit on the other eight participants' six T task runs.
- Five states (pre-cue idle proxy, left, right, feet, tongue), 17 channels, 250 Hz,
  1.5-second windows, 0.5-second stride, fixed quality screen.
- Unlabeled reference: first target T task run, all signal-quality-valid windows;
  no cue labels or expert artifact flags select reference windows. Per-band mean
  spatial covariance whitening and centered/scaled spectral descriptors.
- Source references are likewise each source's first T run; all six source T
  runs supply the supervised source labels. Target personalized models see
  only the first T run labeled windows, with the same quality and training
  annotation rules as v1.0.
- Fixed equal-weight source ensemble, pooled/ensemble mix, and 50/50 source/personal
  mixtures. Nine specified methods; no selection, reference adaptation, or
  fitting using E data. E labels select the identical scored subset.
- Report mean per-participant balanced accuracy (equal per-class weighting),
  pooled accuracy, pooled BA, class recalls, and aggregate confusion matrix.
  Overlapping windows are correlated; do not interpret them as independent subjects.

Unlabeled calibration **does use target data**, unlike the true zero-target
conditions. A first run from a task recording is not a passive resting recording.
The historical dataset was already used during prior development; results are
retrospective and need independent prospective validation. No individual profiles,
subject-level traces, or raw recordings are public. Existing v1.0 virtual-command
behavior remains unchanged; transfer is classification-only, with no claim about
false triggers, medical use, or hardware.

See [metrics.json](metrics.json) and [report.html](report.html).

## Results

| Method | Target T access | Mean participant BA | Pooled accuracy |
|---|---|---:|---:|
| v1.0 pooled baseline | None | 29.67% | 29.85% |
| v1.0 one-run baseline | One labeled run | 39.44% | 39.74% |
| Source ensemble | None | 30.61% | 31.03% |
| Pooled + source ensemble | None | 30.00% | 30.23% |
| Aligned pool | One unlabeled run | 31.30% | 31.63% |
| Aligned ensemble | One unlabeled run | 30.62% | 31.14% |
| Aligned pool + personal | One labeled run | 39.72% | 40.14% |
| Aligned ensemble + personal | One labeled run | 42.25% | 42.72% |
| Raw/aligned combination | One labeled run | 42.21% | 42.56% |
