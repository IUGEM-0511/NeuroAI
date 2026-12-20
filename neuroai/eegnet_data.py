"""Full-cohort EEGMMIDB unilateral motor-imagery data preparation."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

SUBJECTS = tuple(range(1,110))
RUNS = (4,8,12)
TRAIN = tuple(range(1,80))
VALIDATION = tuple(range(80,95))
TEST = tuple(range(95,110))
CHANNELS = ("FC5","FC3","FC1","FCz","FC2","FC4","FC6",
            "C5","C3","C1","Cz","C2","C4","C6",
            "CP5","CP3","CP1","CPz","CP2","CP4","CP6")
FS = 80
SAMPLES = 240
PEAK_LIMIT_UV = 1000.0
PROTOCOL = "eegmmidb-v03-21ch-80hz-0.5to3.5"

@dataclass
class EEGData:
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    runs: np.ndarray
    metadata: dict


def preprocess_epoch(epoch, native_fs):
    """Fixed independent epoch transform, with no fitted population statistics."""
    x = np.asarray(epoch, dtype=np.float64)
    if x.shape != (len(CHANNELS), round(3*native_fs)):
        raise ValueError("Unexpected epoch shape.")
    if native_fs < 80 or not np.isfinite(x).all():
        raise ValueError("Invalid signal or sample rate.")
    if np.max(np.ptp(x,axis=1)) > PEAK_LIMIT_UV:
        raise ValueError("Gross amplitude exceeds fixed quality screen.")
    # Average reference of selected motor electrodes, then per-channel demeaning.
    x = x - x.mean(axis=0,keepdims=True)
    x = x - x.mean(axis=1,keepdims=True)
    filtered = sosfiltfilt(butter(4,[4,35],fs=native_fs,btype="bandpass",output="sos"),x,axis=1)
    ratio = Fraction(FS / native_fs).limit_denominator(1000)
    filtered = resample_poly(filtered,ratio.numerator,ratio.denominator,axis=1)
    if filtered.shape[1] != SAMPLES:
        raise ValueError("Unexpected resampled length.")
    rms = np.sqrt(np.mean(filtered**2))
    if not np.isfinite(rms) or rms < 1e-6:
        raise ValueError("Flat or invalid signal.")
    return np.clip(filtered/rms,-8,8).astype(np.float32)


def load_full(cache, rebuild=False):
    """Process every participant and relevant run; track all exclusions."""
    import mne
    from mne.datasets import eegbci
    cache = Path(cache).expanduser().resolve()
    cache.mkdir(parents=True,exist_ok=True)
    prepared=cache/(PROTOCOL+".npz")
    manifest=cache/(PROTOCOL+".json")
    if not rebuild and prepared.exists() and manifest.exists():
        meta=json.loads(manifest.read_text())
        if meta["protocol"]==PROTOCOL:
            with np.load(prepared,allow_pickle=False) as f:
                return EEGData(f["x"],f["y"],f["groups"],f["runs"],meta)
    xs,ys,gs,rs=[],[],[],[]
    counts=[]; files=[]
    for s in SUBJECTS:
        paths=eegbci.load_data(s,list(RUNS),path=cache,update_path=False,verbose="ERROR")
        for run,path in zip(RUNS,paths):
            path=Path(path)
            r=mne.io.read_raw_edf(path,preload=True,verbose="ERROR")
            eegbci.standardize(r)
            r.pick(list(CHANNELS)).reorder_channels(list(CHANNELS))
            native=float(r.info["sfreq"])
            data=r.get_data()*1e6
            events,_=mne.events_from_annotations(r,event_id={"T1":1,"T2":2},verbose="ERROR")
            anns=[a for a in r.annotations if a["description"] in ("T1","T2")]
            if len(events)!=len(anns): raise ValueError(f"Annotation mismatch for {s}/{run}")
            row={"subject":s,"run":run,"annotated":len(events),"retained":0,"left":0,"right":0,
                 "excluded_short":0,"excluded_quality":0}
            for event,ann in zip(events,anns):
                label=int(event[2]-1)
                if label != (0 if ann["description"]=="T1" else 1):
                    raise ValueError("Event label mismatch.")
                start=int(event[0]-r.first_samp+round(.5*native))
                end=start+round(3*native)
                # 0.5–3.5 s after the cue, strictly within the labeled interval.
                if float(ann["duration"])+1e-5 < 3.5 or start<0 or end>data.shape[1]:
                    row["excluded_short"]+=1
                    continue
                try: x=preprocess_epoch(data[:,start:end],native)
                except ValueError:
                    row["excluded_quality"]+=1
                    continue
                xs.append(x);ys.append(label);gs.append(s);rs.append(run)
                row["retained"]+=1;row["left" if label==0 else "right"]+=1
            counts.append(row)
            files.append({"recording":f"S{s:03d}/S{s:03d}R{run:02d}.edf",
                          "native_sampling_hz":native,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                          "bytes":path.stat().st_size})
        if s%10==0 or s==109:
            print(f"Prepared {s}/109 participants: {len(ys)} usable epochs",flush=True)
    x=np.asarray(xs,dtype=np.float32); y=np.asarray(ys,dtype=np.int64)
    groups=np.asarray(gs,dtype=np.int64); runs=np.asarray(rs,dtype=np.int64)
    if len(files)!=327 or len(set(f["recording"] for f in files))!=327: raise ValueError("Incomplete cohort download.")
    if x.shape!=(len(y),len(CHANNELS),SAMPLES): raise ValueError("Invalid prepared data.")
    meta={"protocol":PROTOCOL,"dataset":"https://physionet.org/content/eegmmidb/1.0.0/",
          "all_participants_attempted":109,"recordings":files,"run_counts":counts,
          "participants_with_usable_epochs":len(set(groups)),
          "annotated_trials":sum(r["annotated"] for r in counts),"retained_trials":len(y),
          "excluded_short":sum(r["excluded_short"] for r in counts),
          "excluded_quality":sum(r["excluded_quality"] for r in counts),
          "channels":list(CHANNELS),"sampling_hz":FS,"samples_per_epoch":SAMPLES,
          "epoch_seconds_after_cue":[.5,3.5],"quality_threshold_uv":PEAK_LIMIT_UV}
    assert meta["annotated_trials"]==meta["retained_trials"]+meta["excluded_short"]+meta["excluded_quality"]
    np.savez_compressed(prepared,x=x,y=y,groups=groups,runs=runs)
    manifest.write_text(json.dumps(meta,indent=2)+"\n")
    return EEGData(x,y,groups,runs,meta)
