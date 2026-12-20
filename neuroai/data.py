"""Load labeled EEG trials; never upload neural data."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

CHANNELS = ('C3', 'Cz', 'C4')
LABELS = ('Left hand', 'Right hand')

@dataclass
class Trials:
    x: np.ndarray  # trials x channels x samples, microvolts
    y: np.ndarray  # 0: left, 1: right
    groups: np.ndarray
    fs: float
    source: str
    group_kind: str


def synthetic(seed=42):
    """Clearly labeled simulated signals, with a deliberately learnable pattern."""
    rng = np.random.default_rng(seed)
    fs = 160.0
    t = np.arange(321) / fs
    x, y, groups = [], [], []
    for person in range(4):
        for label in (0, 1):
            for trial in range(12):
                signal = rng.normal(0, 4, size=(3, len(t)))
                for channel in range(3):
                    amplitude = 9.0 + rng.normal(0, 1)
                    if (label == 0 and channel == 2) or (label == 1 and channel == 0):
                        amplitude *= 0.3
                    signal[channel] += amplitude * np.sin(2*np.pi*10*t + rng.uniform(0, 2*np.pi))
                    signal[channel] += 3*np.sin(2*np.pi*20*t + rng.uniform(0, 2*np.pi))
                x.append(signal); y.append(label); groups.append(f'Simulated subject {person+1}')
    return Trials(np.array(x), np.array(y), np.array(groups), fs, 'SYNTHETIC DEMO (not human EEG)', 'simulated subject')


def eegbci_trials(subjects, cache=None):
    """PhysioNet EEGMMIDB: runs 4/8/12, imagined left/right fist movements only."""
    import mne
    from mne.datasets import eegbci
    subjects = sorted(set(int(s) for s in subjects))
    if not subjects or min(subjects) < 1 or max(subjects) > 109:
        raise ValueError('Choose subjects 1–109.')
    if cache is not None:
        cache = str(Path(cache).expanduser().resolve())
        Path(cache).mkdir(parents=True, exist_ok=True)
    x, y, groups = [], [], []
    fs = None
    for subject in subjects:
        for run in (4, 8, 12):
            files = eegbci.load_data(subject, [run], path=cache, update_path=False, verbose=False)
            raw = mne.io.read_raw_edf(files[0], preload=True, verbose=False)
            eegbci.standardize(raw)
            raw.pick(list(CHANNELS)).reorder_channels(list(CHANNELS))
            current_fs = float(raw.info['sfreq'])
            if fs is not None and fs != current_fs:
                raise ValueError('Inconsistent sample rates.')
            fs = current_fs
            events, event_id = mne.events_from_annotations(raw, event_id={'T1': 1, 'T2': 2}, verbose=False)
            epochs = mne.Epochs(raw, events, event_id=event_id, tmin=0.5, tmax=2.5,
                                baseline=None, preload=True, verbose=False)
            x.extend(epochs.get_data() * 1e6)  # MNE volts → microvolts
            y.extend(epochs.events[:, 2] - 1)
            group = f'S{subject:03d}' if len(subjects) > 1 else f'Run {run}'
            groups.extend([group] * len(epochs))
    return Trials(np.asarray(x), np.asarray(y), np.asarray(groups), fs,
                  'PhysioNet EEG Motor Movement/Imagery Dataset',
                  'participant' if len(subjects) > 1 else 'recording run')
