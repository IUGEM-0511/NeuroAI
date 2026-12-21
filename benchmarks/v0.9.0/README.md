# NeuroAI v0.9.0 — compact hybrid decoder and Signal Lab

## Training and selection protocol

1. Keep the matched BNCI 2a 17 motor-channel, 250 Hz, 1.5 s trailing window and 0.5 s step. Active training windows are non-artifact and fully within the stable reference imagery interval. The independent activity heads and classical CSP/covariance classifiers are from v0.8 T-only calibration.
2. Train a small EEGNet-inspired four-class motor imagery network on pooled stable imagery from T task runs 1–4 (6,306 windows, fixed 8 epochs), then fine-tune a clone per participant (3 epochs, class-balanced cross-entropy). Preprocessing is common-average reference, within-window centering, window-local anti-aliased downsampling to 125 Hz, global window RMS normalization. Architecture: 8 temporal filters, 2 depthwise spatial filters per temporal filter, 16-channel depthwise/separable temporal layer, average pooling/dropout and four-class linear readout; 1,420 trainable parameters. PyTorch 2.8.0+CPU locally.
3. Refit the corresponding v0.8 classical components on the first four T runs for selection only. Use final two T task runs plus held-back eligible T lab-rest segment for validation; no E labels enter fitting or choices. Test neural fusion weights 0, 0.25, 0.5, 0.75, 1.0. Choose classification fusion by mean participant **five-state** balanced accuracy, separate command fusion and policy by constrained correct active event rate (idle <=1%, transition <=2%, lab rest <=0.5% in T). Selected classification weight 0.25, command weight 0.00; the neural scores do not drive issued commands in the selected policy. 240 policy/fusion candidates. Selected policy `{"risk_weight": 0.5, "smooth": 0.6, "active": 0.7, "intent": 0.45, "margin": 0.05, "dwell": 2, "release": 0.3, "release_windows": 2, "cooldown": 3}`. Validation idle 0.24%, transition 1.76%, rest 0.45%, correct active event rate 5.44%; constraints met: True.
4. Freeze choices then retrain the pooled and personal networks on all T (9,449 active windows); use all-T v0.8 classical profiles. No new action cohort; E is the previously reported cross-session historical regression. All selections take place before E and external recorded-rest replay. The v0.8 reference was re-evaluated in the same loops and matches prior E aggregates.

## Paired E results

| Metric | v0.8 | v0.9 |
|---|---:|---:|
| Five-state mean participant BA | 50.42% | 50.49% |
| Pre-cue idle command events | 11 (0.44%) | 12 (0.48%) |
| Unscored transition/artifact commands | 445 | 462 |
| Active command-window rate | 6.05% | 6.42% |
| Accuracy among active issued commands | 80.76% | 76.82% |
| Correct active events | 470 | 474 |
| Trials with correct active command | 19.85% | 20.02% |
| Median first correct delay (conditional) | 2.440 s | 2.428 s |
| Matched external rest commands/model-minute | 1.314 | 1.355 |
| New external rest commands/model-minute | 1.195 | 1.218 |


The complete E stream consists of 41,634 overlapping windows, 12,132 valid labeled windows, 9,618 stable active and 2,514 pre-cue idle. 29,502 other windows are not all known false events. Correct action trial coverage 20.02% out of 2,368 eligible trials. Delay is measured relative to the predefined imagery interval start (2.5 s after trial start), conditional on first correct event; not processing speed. Higher coverage and slightly shorter conditional delay are accompanied by lower accepted accuracy and increased unscored events. The changes are small, not evidence of a general superiority or statistical significance.

## External real resting EEG

| Cohort | Files | Model-minutes | v0.8 events | v0.9 events | v0.8 / min | v0.9 / min |
|---|---:|---:|---:|---:|---:|---:|
| matched_70_109 eyes open | 40 | 359.9 | 489 | 502 | 1.359 | 1.395 |
| matched_70_109 eyes closed | 40 | 359.9 | 457 | 473 | 1.270 | 1.314 |
| new_60_69 eyes open | 10 | 89.8 | 108 | 111 | 1.202 | 1.235 |
| new_60_69 eyes closed | 10 | 90.0 | 107 | 108 | 1.189 | 1.200 |
| Matched total | 80 | 719.7 | 946 | 975 | 1.314 | 1.355 |
| New total | 20 | 179.8 | 215 | 219 | 1.195 | 1.218 |


Same v0.8 baseline groups 70–109; additional predeclared 60–69, runs 1 and 2, not used for v0.9 training or selection. These are newly tested resting records, not necessarily new people relative to earlier imagery tasks. All baseline records are 160 Hz, exact channel montage verified and each completed 1.5 s window resampled independently to 250 Hz. Each file is replayed against nine frozen 2a profiles. Model-minutes sum recording × profile exposure, not unique recording minutes or independent participant-minutes. No imagery accuracy can be measured on baseline records.

## Signal Lab local dashboard

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
python -m neuroai.dashboard
# Open http://127.0.0.1:8765/ on the same machine.
```

Default synthetic waveform demo deliberately uses a random-data classical calibration; the neural head is disabled in that mode. This illustrates local stream processing, confidence display and virtual output plumbing, not genuine imagery accuracy.

For a locally present, authorized recorded EEG file and the fitted profiles from the reproducible benchmark:

```bash
python -m neuroai.dashboard --replay data/bnci2a/A01E.mat --profile 1 --consent-replay
# Optional: append --preserve-v08-gate to keep the previous command thresholds.
```

The first task run is replayed, no label or cue is passed to the decoder. Match the participant profile to the recording; no automatic identity inference. Python generates actual decoded scores and virtual commands; four-channel waveform displays last two seconds. Browser start/pause/stop/reset, signal quality, elapsed replay time, processing milliseconds and virtual cursor. Binds only 127.0.0.1, rejects other Host and Origin headers, only serves a fixed HTML page and small action requests. No public server, recording upload, or physical device control. Replay advances one 0.5 s block at a time on client polling, so wall-clock playback can be slightly slower than recorded signal time.

The optional preserve-v08-gate setting reuses the v0.8 policy and classical command intent while retaining hybrid display scores. The control policy is not automatically tuned on E. The paired benchmark tests both reference and selected v0.9 policy; the fallback command decisions equal reference decisions for the same classical model and input.

## Reproduction

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.hybrid_benchmark --fresh-rest --workers 2 --torch-threads 2
python -m neuroai.hybrid_report --directory reports/v0.9.0
python -m unittest discover -s tests -p 'test_hybrid_v09.py' -v
python -m pip install -r requirements-lsl.txt
python -m neuroai.lsl_loopback --hybrid reports/v0.9.0
```

If prior v0.8 profiles are absent, they are recreated from T. The manual benchmark downloads 18 MAT recordings and 100 EDF baselines. CPU only; no paid API. Local profile state dict loaded with weight-only deserialization. Local tests: 37 v0.6–v0.9 tests, desktop/mobile Chromium controls and layout, 30 s recorded replay/58 decoded windows, pylsl 1.20.1 synthetic loopback (500 samples/2 windows; multicast warning in same-host environment). No physical headset connected. Actual benchmark metrics and aggregate report only; no weights, raw signals or personal event traces in the repository.

References: [EEGNet: Lawhern et al., 2018](https://doi.org/10.1088/1741-2552/aace8c), [BCI Competition IV 2a](https://www.bbci.de/competition/iv/desc_2a.pdf), [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/).
