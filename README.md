# NeuroAI

A transparent, local-first Python starter for EEG-based brain–computer interface (BCI) research. Version 0.1.0 focuses on classifying **imagined left- versus right-hand movement** and generating reproducible visual reports without purchasing a headset or using a paid AI API.

## What works today

- Synthetic dataset for immediate offline learning and pipeline testing (not real EEG).
- Optional download of public PhysioNet EEG Motor Movement/Imagery recordings via MNE.
- Six interpretable log band-power features (mu and beta bands at C3, Cz and C4).
- Train-only feature standardization and logistic regression, with leave-one-group-out cross-validation to reduce leakage across recordings or participants.
- Local HTML report with waveforms, frequency spectrum, confusion matrix and per-fold results plus machine-readable JSON.
- Unit tests, including report generation, with a CI workflow.

## Quick start

Python 3.10–3.12 recommended. From this repository:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m neuroai
```

Open `reports/report.html` in your browser. The application does not require internet access once its dependencies are installed. Any synthetic score is a software sanity check, **not** evidence of human BCI performance.

### Evaluate real public EEG

```bash
python -m pip install -r requirements-eeg.txt
python -m neuroai --source physionet --subjects 1 2 3 --cache data --output reports/physionet
```

The first real-data run downloads EDF recordings from PhysioNet. The loader uses runs 4, 8 and 12 (imagined unilateral fist movement), labels T1 as left and T2 as right, and extracts 0.5–2.5 seconds after each cue. For multiple participants, entire participants are held out. For one participant, entire runs are held out. Reports and datasets are ignored by Git: do not commit neural recordings, credentials or patient data. This version has no artifact rejection or subject-selection automation; treat noisy epochs and small samples cautiously. No benchmark score for human recordings is claimed until verified empirically.

### Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- [x] Offline synthetic demo and grouped baseline
- [x] Public EEG data loader and report generator
- [ ] Verify public-data execution and publish reproducible benchmark results
- [ ] Add artifact detection, CSP baseline and participant-level confidence intervals
- [ ] Interactive local analysis and import/export workflows
- [ ] Optional non-invasive EEG device integrations, with explicit consent

## Data citation

- [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
- [MNE-Python EEGBCI dataset documentation](https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html)
- Schalk et al., *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System*, IEEE Transactions on Biomedical Engineering 51(6), 2004. DOI: 10.1109/TBME.2004.827072.
- Goldberger et al., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 101(23), 2000. DOI: 10.1161/01.CIR.101.23.e215.

Check the original dataset terms before redistribution or commercial use. This repository does not bundle any human recordings.

## Scope and ethics

For education and research only, not clinical diagnosis, treatment, stimulation, surveillance, or generic thought reading. Human neural recordings are sensitive; obtain explicit consent for collection and processing, and avoid unnecessary data sharing. Synthetic scores cannot establish clinical utility or real-world robustness. This demonstration does not control external hardware.
