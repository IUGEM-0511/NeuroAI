# NeuroAI v0.6.0 — Five-state EEG and virtual command control

## Protocol

- [BCI Competition IV 2a](https://www.bbci.de/competition/iv/desc_2a.pdf): 9 participants, two sessions, 18 MAT files. Left hand, right hand, both feet and tongue imagery. Pre-cue fixation is an **idle proxy**, not independently annotated free-living idle.
- [BCI Competition IV 2b](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_004.html): separate previously unused dataset, 9 participants, 18 MAT files, 3 bipolar EEG channels at 250 Hz. Subject identity overlap between datasets is not established. The external test is dataset-disjoint, not a claim about independently verified participant identities.
- All analysis uses 250 Hz, 1.5-second windows, 0.5-second continuous stride. Fixed bandpass filters operate within the completed window only. For 2a, use 17 matched central motor channels and average reference; for the separate 3-channel branch use C3/Cz/C4 without common average owing to montage differences. Features: 5 band-specific regularized covariance matrices, arithmetic-reference whitened log-covariance vectors, relative log band power, logistic classifiers. This is an inspired covariance model, not an exact Riemannian geometric-mean reproduction.
- Fitting: personalized hierarchical logistic classifier (active vs idle, then 4 imagery classes) uses each participant's T recordings. Last T run is held out for a pooled validation threshold search; after fixed hyperparameter selection the final fit uses all T runs. T windows containing expert-marked artifacts are excluded from training. No E recordings are used in fitting or selection. E is historical regression (the cohort was previously evaluated in v0.4/v0.5 for binary hand imagery).
- Five-state scoring: only windows falling wholly inside 0–2 s pre-cue fixation or 2.5–6 s task interval are labeled. Artifact-marked trials and other windows are unscored. Streaming predicts on the **entire regular grid**, including transition and artifact-marked windows, with signal-quality screen only. Ground-truth cue/label and artifact flags are used for reporting, not input to the command gate.
- Binary transfer: separate three-channel model uses 2a T hand epochs 0.5–2.0 s after cue; six source people for candidate fitting and three for validation. Candidate mode and logistic regularization selected using only source T, then refit all 9. Test 2b at 0.5–2.0 s after its 3 s cue; exclude annotated artifacts and fixed signal-quality failures. No target data used in fitting, tuning, or adaptation. Source T labels total 1,163, target annotated 6,520, retained 5,267, excluded 1,253. 2b uses bipolar recording whereas 2a uses monopolar recording, so the domain shift is substantial. Binary target results cannot be compared directly with 2a five-class or v0.5 personalized binary results.

## Results: five-state stream

| Metric | Result |
|---|---:|
| T labeled calibration windows | 11,914 |
| E continuous windows | 41,634 |
| E quality-valid labeled windows | 12,132 |
| Mean participant balanced accuracy | **49.55%** |
| Pooled accuracy | 49.95% |
| Binary balanced accuracy on independent 2b | 63.66% |

Five-state balanced chance level is 20%. Overlapping windows are not independent trials. Per-class pooled recall:

| State | Recall |
|---|---:|
| idle | 63.44% |
| left | 43.16% |
| right | 46.21% |
| feet | 49.06% |
| tongue | 47.25% |

## Command gate

Validation-only search uses active score and maximum conditional intent score with a 10% pre-cue idle candidate-rate target on T; selected active ≥ 0.90, intent ≥ 0.50. The fixed two-window dwell and three-window cooldown are applied on the full E grid; they are not tuned using E. T validation idle candidate rate 9.80%; on E it is higher.

| E stream metric | Result |
|---|---:|
| Idle windows (pre-cue proxy) | 2,514 |
| Idle candidates before dwell/cooldown | 379 (15.08%) |
| Idle command events after dwell/cooldown | **55 (2.19%)** |
| Active windows | 9,618 |
| Active command events | 1,020 (10.61%) |
| Correct among active accepted commands | 678 / 1,020 (66.47%) |
| Unscored transition/artifact windows | 29,502 |
| Commands in unscored windows | 1,607 |
| All command events | 2,682 |

A window-event rate is not a per-minute spontaneous-idle false trigger rate. The gate suppresses many commands but also reduces active coverage; the high number of commands in unscored periods means the model is not ready for autonomous action or hardware control. Output scores are not probability-calibration guarantees. No live recording or clinical validation.

## Virtual demo and stream input

The public `demos/command_playground.html` uses explicitly hand-authored synthetic output events. Play, step, seek, reset and stop control a virtual object (left/right, feet moves up, tongue selects; no accepted command holds). The benchmark generates a private real-recording-derived replay in `reports/v0.6.0/recorded_demo.html`. It contains precomputed outputs, not a live browser decoder.

The `StreamDecoder` interface accepts ordered microvolt chunks at 250 Hz in the exact 17-channel order; explicit consent required. It outputs virtual command codes only. Input sequence gaps stop the decoder; stop is latched until resume. No device SDK, LSL connection, sensor purchase or physical actuator is implemented. Sample timestamps and real sampling rate must be validated by device integrators. The locally generated participant-specific profiles are research artifacts, not generalized device models.

```python
from neuroai.command_data import CHANNELS
from neuroai.command_stream import StreamDecoder, load_local_profile
model, gate = load_local_profile("reports/v0.6.0/local_profiles.json", 1)
# Only with explicit consent and verified units/montage/rate:
decoder = StreamDecoder(model, gate, CHANNELS, 250, consent=True)
# events = decoder.push(chunk_microvolts, start_index=0)
# decoder.stop()
```

## Reproduce

Python 3.12; CPU-only; no paid API. First run downloads approximately 1.2 GiB of public MAT recordings. From repository root:

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0
python -m neuroai.command_benchmark --output reports/v0.6.0
python -m neuroai.command_report --directory reports/v0.6.0
python -m unittest discover -s tests -p 'test_command_v06.py' -v
```

Only aggregate metrics and a synthetic demonstration are published; raw EEG, personally fitted models, individual metrics and recording-derived replay events remain local. The GitHub manual benchmark uploads aggregate metrics only. Source: [BNCI catalogue](https://bnci-horizon-2020.eu/database/data-sets), [Tangermann et al.](https://doi.org/10.3389/fnins.2012.00055), [Barachant et al.](https://doi.org/10.1109/TBME.2011.2172210). Research prototype; not a medical device or a general thought reader.
