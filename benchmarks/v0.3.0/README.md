# NeuroAI v0.3.0 — full-cohort EEGNet benchmark

Real human EEG from [PhysioNet EEGMMIDB v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/). The entire cohort of 109 participants is represented, using all **327 relevant unilateral motor-imagery EDF recordings** (runs 4, 8 and 12). Other recordings in the dataset cover different experimental tasks and are intentionally not part of this binary left-versus-right task.

- 4,918 annotated cues; 4,865 usable trials; 1 short/incomplete and 52 gross-quality exclusions.
- 21 motor-region electrodes; 160 or 128 Hz native signals resampled to 80 Hz.
- Train S001–S079 (3,513 trials); validation S080–S094 (695); untouched zero-calibration test S095–S109 (657).
- Primary metric: mean of participant-level balanced accuracy; 50% binary chance reference. Pooled accuracy is secondary.

## Validation and model selection

| Model | Mean participant balanced accuracy | Pooled accuracy |
|---|---:|---:|
| eegnet_8x2 (selected) | 65.99% | 65.76% |
| eegnet_16x2 | 65.55% | 65.04% |
| ensemble | 65.80% | 65.47% |
| CSP + LDA reference | 61.75% | 61.44% |

EEGNet architecture: temporal convolution, depthwise spatial convolution, separable temporal convolution, batch normalization, ELU, average pooling, dropout and linear classification. Two fixed configurations (8 and 16 temporal filters, depth multiplier 2) and their probability ensemble were compared on the validation set. AdamW with cosine learning-rate decay, up to 28 epochs, patience 8; weights constrained by max norm. Participant-weighted loss, mirrored left/right training augmentation with flipped labels and small Gaussian noise were train-only. The selected neural model was **eegnet_8x2**. No choice or epoch was selected using final test labels.

## Final test (unseen participants, no calibration)

| Model | Mean participant balanced accuracy | Pooled accuracy |
|---|---:|---:|
| Selected EEGNet: eegnet_8x2 | 62.17% | 62.10% |
| CSP + LDA reference | 56.77% | 56.77% |

The selected EEGNet achieved **62.17% mean participant balanced accuracy** and **62.10% pooled accuracy** (408/657 correct predictions). The classical comparison uses the same signals and subject partition; these scores are not directly comparable to v0.2.0's different cohort, preprocessing and split.

| Participant | Usable trials | Balanced accuracy |
|---|---:|---:|
| S095 | 41 | 71.07% |
| S096 | 45 | 64.82% |
| S097 | 45 | 50.20% |
| S098 | 45 | 55.83% |
| S099 | 44 | 46.58% |
| S100 | 36 | 50.00% |
| S101 | 45 | 54.15% |
| S102 | 45 | 73.32% |
| S103 | 44 | 73.08% |
| S104 | 42 | 59.52% |
| S105 | 45 | 54.55% |
| S106 | 45 | 69.64% |
| S107 | 45 | 75.30% |
| S108 | 45 | 84.49% |
| S109 | 45 | 50.00% |

Confusion matrix (actual rows; predicted columns):

| | Left | Right |
|---|---:|---:|
| Left | 213 | 118 |
| Right | 131 | 195 |

## Personal calibration — separate test protocol

Use each eligible test participant's runs 4 and 8 to adapt only the pretrained EEGNet classifier (five fixed AdamW steps), then evaluate on that participant's run 12. Compare against the same global model on the exact same run-12 trials. This is a supervised personalized protocol, **not the independent zero-calibration score**.

| Model | Mean participant balanced accuracy | Pooled accuracy |
|---|---:|---:|
| Global EEGNet, run 12 only | 62.92% | 62.44% |
| Classifier calibrated on runs 4 + 8 | 62.76% | 62.44% |

Excluded from calibration for missing class coverage: none.

## Reproduction

Install CPU PyTorch and the pinned EEG dependencies, then run:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-eegnet.txt
python -m neuroai.eegnet_benchmark --cache data --output reports/v0.3.0 --epochs 28 --patience 8 --threads 4
python -m unittest discover -s tests -v
```

First execution downloads ~834 MB of files. The local cache includes processed arrays; pass --rebuild to regenerate them. The manual Full-cohort EEGNet workflow can reproduce the experiment without paid GPU resources.

- [metrics.json](metrics.json): exact scores, training histories, split counts and library versions.
- [data_manifest.json](data_manifest.json): all 327 source SHA-256 checksums and run-level quality counts.
- [model_parameters.json](model_parameters.json): portable numerical neural weights. Restoring these reproduced **all 657 held-out class predictions** exactly.
- [report.html](report.html): offline HTML results, download and open locally.

The input epoch is 0.5–3.5 s after cue, excluding truncated/nonfinite/flat epochs and epochs with >1000 µV peak-to-peak amplitude. Selected-channel average reference, per-channel demeaning, fixed 4–35 Hz Butterworth filtering, anti-aliased resampling, per-epoch RMS normalization and ±8 clipping are independent per epoch. No population scaler or test labels are used in preprocessing.

## Limitations

One public dataset, constrained cues, fixed split, modest cohort and no independent external-device validation. Participant-level variation and different acquisition sample rates remain important. The task is binary cued motor imagery, **not free-form thought reading or general AI brain integration**. The models are not fit for clinical diagnosis, real-time safety-critical BCI control, or consequential decisions. Personalized scores use labeled calibration data. No statistical significance or state-of-the-art claim is made. The two configurations and fixed augmentation were chosen as a CPU-feasible experiment, not an exhaustive hyperparameter search.

## Sources

- Lawhern et al. (2018), *EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces*, Journal of Neural Engineering 15, 056013. DOI: 10.1088/1741-2552/aace8c.
- Schalk et al. (2004), *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System*, IEEE TBME 51(6), DOI: 10.1109/TBME.2004.827072.
- [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/).
