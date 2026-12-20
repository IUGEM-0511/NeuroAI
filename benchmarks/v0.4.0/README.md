# NeuroAI v0.4.0: architecture comparison and external transfer

## PhysioNet EEGMMIDB

All 109 participants and 327 relevant recordings; 4,865 retained trials from 4,918 cue annotations. Identical v0.3 preprocessing (21 electrodes, 80 Hz, 0.5–3.5 s after cue, 4–35 Hz, epoch-local referencing and normalization), allocation and source manifest. 79 training participants (3,513 trials), 15 validation (695) and 15 historical regression (657).

The v0.3 trained EEGNet is frozen. The two FBCNet-inspired variants use five frequency banks, grouped spatial filters, SiLU and four temporal log-variance windows; the compact ShallowConvNet-inspired network uses temporal and spatial convolution, square/log-average-pooling. These are original reduced-size implementations inspired by the published architectures, not exact reproductions or directly comparable paper benchmarks. New networks train with AdamW, cosine schedule, equalized participant weighting, mirrored electrodes with flipped labels, and validation early stopping. A fixed 0.25-step convex mixture grid is selected exclusively on validation mean participant balanced accuracy; exact ties favor fewer components. All checkpoints and weights are fixed before computing historical regression metrics.

| Model | Validation mean participant BA | Regression mean participant BA | Regression pooled accuracy |
|---|---:|---:|---:|
| eegnet_8x2 | 65.99% | 62.17% | 62.10% |
| fbc_12 | 66.00% | 61.00% | 61.04% |
| fbc_20 | 65.84% | 59.68% | 59.67% |
| shallow_16 | 67.29% | 60.57% | 60.27% |
| Validation-selected model/fusion | 67.29% | 60.57% | 60.27% |

Selected weights: **shallow_16: 100%**. Historical regression difference from frozen v0.3: -1.60 percentage points; descriptive paired participant bootstrap 95% interval [-5.13, +1.55] pp (10,000 resamples, seed 42). It is not a confirmatory significance test. All scores include explicit per-participant results and confusion matrices in metrics.json. Exported model predictions were verified against the training instance on all 657 regression trials.

The v0.3 test participants are already publicly evaluated; **do not describe v0.4 as an untouched test on PhysioNet**. No test-driven checkpoint or fusion selection is performed in this run. A binary balanced-accuracy chance reference is 50%.

## Independent dataset: BNCI 2014-001

The separate transfer experiment trains only a 17-electrode FBCNet-inspired model on the original 79 PhysioNet training people, selecting its epoch exclusively on the original 15 validation people. The target is the independent [BCI Competition IV dataset 2a](https://www.bbci.de/competition/iv/desc_2a.pdf), 9 participants, 2 sessions, 18 MAT files, 250 Hz, and 2,592 annotated hand imagery trials across both sessions. The 17 electrodes common to the source and target are aligned. Source prepared data are subset, common-average re-referenced and RMS-normalized; prior clipping in the source cache may introduce minor differences. Target raw microvolt trials are filtered 4–35 Hz, cut 0.5–3.5 s after cue (=2.5–5.5 s after trial onset), resampled to 80 Hz and normalized. Native artifact flags and the fixed peak-to-peak/finite/flat quality screens are applied. Non-hand imagery classes are excluded.

| Target session | Retained trials | Mean participant BA | Pooled accuracy |
|---|---:|---:|---:|
| T | 1,163 | 73.38% | 73.26% |
| E | 1,183 | 72.85% | 73.12% |
| Combined | 2,346 | **73.05%** | 73.19% |

No target labels, calibration, or target-selected hyperparameters are used before scoring. The **17-channel transfer network is distinct from the 21-channel main model**, so this is external evidence for the transfer pipeline, not proof of external accuracy of the primary fusion. Target data hashes, exclusions and prediction verification count are in external_metrics.json; no raw data are redistributed. All 18 sessions are included. Results are research-oriented, not clinical validation or real-time operational evidence.

## Reproduce

From the repository root, Python 3.12:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-eegnet.txt
python -m neuroai.ensemble_benchmark --cache data --output reports/v0.4.0
python -m neuroai.external_benchmark --cache data --output reports/v0.4.0
python -m neuroai.ensemble_report --directory reports/v0.4.0
python -m unittest discover -s tests -v
```

The downloads total about 1.6 GB and are cached locally. The manual multi-model workflow reproduces aggregate outputs. Hardware and package/platform differences may cause small numerical variation. The published models are non-executable numeric JSON.

```python
from neuroai.ensemble import load_bundle, predict_bundle
bundle = load_bundle("benchmarks/v0.4.0/model_parameters.json")
# epochs must be the prepared finite N x 21 x 240 array in eegnet_data.CHANNELS order.
# probabilities = predict_bundle(bundle, epochs)
from neuroai.external_benchmark import load_transfer, predict_transfer, COMMON
transfer = load_transfer("benchmarks/v0.4.0/transfer_model.json")
# common_epochs must be prepared N x 17 x 240 in COMMON order.
# probabilities = predict_transfer(transfer, common_epochs)
```

## References

- Mane et al. [FBCNet](https://arxiv.org/abs/2104.01233), 2021.
- Schirrmeister et al. [Deep learning with convolutional neural networks for EEG decoding and visualization](https://doi.org/10.1002/hbm.23730), 2017.
- Lawhern et al. [EEGNet](https://doi.org/10.1088/1741-2552/aace8c), 2018.
- [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/).
- Tangermann et al. [Review of the BCI Competition IV](https://doi.org/10.3389/fnins.2012.00055), 2012; [BNCI Horizon data sets](https://bnci-horizon-2020.eu/database/data-sets).
