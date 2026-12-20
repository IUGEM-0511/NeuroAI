"""Recorded EEG loaders for cue-based multi-command and cross-dataset experiments."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import shutil
import time
import numpy as np
from scipy.io import loadmat

RATE=250
WINDOW=375  # 1.5 seconds
STEP=125   # 0.5 seconds
# BNCI 2a montage order: Fz, FC3,..., C5,..., CP4,...
CHANNELS=("FC3","FC1","FCz","FC2","FC4","C5","C3","C1","Cz","C2","C4","C6","CP3","CP1","CPz","CP2","CP4")
A_IX=np.arange(1,18)
THREE=("C3","Cz","C4")
A_THREE=np.array([7,9,11])
LABELS=("idle","left","right","feet","tongue")
UNKNOWN=-1


def download_dataset(cache,kind):
    if kind not in ("a","b"):raise ValueError("Expected dataset a or b.")
    folder=Path(cache)/("bnci2"+kind);folder.mkdir(parents=True,exist_ok=True)
    code="001-2014" if kind=="a" else "004-2014"
    prefix="A" if kind=="a" else "B"
    names=[f"{prefix}{i:02d}{s}.mat" for i in range(1,10) for s in "TE"]
    def one(name):
        p=folder/name
        if not p.exists():
            tmp=p.with_suffix(".download")
            for attempt in range(5):
                try:
                    with urlopen(f"https://bnci-horizon-2020.eu/database/data-sets/{code}/{name}",timeout=90) as source, tmp.open("wb") as dest:
                        shutil.copyfileobj(source,dest)
                    tmp.replace(p);break
                except OSError:
                    if attempt==4:raise
                    time.sleep(2+attempt*3)
        return p
    with ThreadPoolExecutor(max_workers=4) as pool:return list(pool.map(one,names))


def runs(path,kind):
    expected=["left hand","right hand","feet","tongue"] if kind=="a" else ["left hand","right hand"]
    columns=25 if kind=="a" else 6
    for i,r in enumerate(np.atleast_1d(loadmat(path,struct_as_record=False,squeeze_me=True)["data"])):
        y=np.atleast_1d(r.y).astype(int)
        if not y.size:continue
        starts=np.atleast_1d(r.trial).astype(int)-1
        bad=np.atleast_1d(r.artifacts).astype(bool)
        if (r.fs!=RATE or r.X.shape[1]!=columns or not len(starts)==len(y)==len(bad)
            or list(map(str,np.atleast_1d(r.classes)))!=expected or not np.isin(y,np.arange(1,len(expected)+1)).all()):
            raise ValueError(f"Unexpected {kind} recording schema.")
        if (np.diff(starts)<=0).any() or (starts<0).any():
            raise ValueError("Invalid trial coordinates.")
        yield i,r.X,starts,y,bad


def quality(w):
    """Signal-only fixed screen; no artifact labels or cues used for inference."""
    if w.ndim!=3 or w.shape[-1]!=WINDOW:raise ValueError("Expected N x channels x 375.")
    finite=np.isfinite(w).all(axis=(1,2))
    good=np.zeros(len(w),dtype=bool)
    q=w[finite]
    if len(q):
        good[finite]=(np.ptp(q,axis=-1).max(1)<=1000)&(np.std(q,axis=-1).mean(1)>1e-6)
    return good


def epochs_at(raw,ends,channels):
    ix=np.asarray(ends)[:,None]-WINDOW+np.arange(WINDOW)
    if ix.min()<0 or ix.max()>=len(raw):raise ValueError("Window outside recording.")
    return raw[ix][:,:,channels].transpose(0,2,1).astype(np.float32)


def stream_truth(ends,starts,y,bad):
    """Reference labels only for scoring; no access by the inference/gate."""
    trial=np.searchsorted(starts,ends-1,side="right")-1
    safe=np.maximum(trial,0);relative=ends-starts[safe]
    valid=(trial>=0)&~bad[safe]
    out=np.full(len(ends),UNKNOWN,dtype=int)
    # Entire window lies within pre-cue fixation or imagery interval.
    out[valid&(relative>=WINDOW)&(relative<=2*RATE)]=0
    active=valid&(relative-WINDOW>=int(2.5*RATE))&(relative<=6*RATE)
    out[active]=y[safe[active]]
    return out


def training_windows(raw,starts,y,bad):
    # Fixed grid on the full recording, matching the E-session stream.
    ends=np.arange(WINDOW,len(raw)+1,STEP)
    truth=stream_truth(ends,starts,y,bad)
    ix=truth>=0
    return epochs_at(raw,ends[ix],A_IX),truth[ix]


def binary_windows(path,kind):
    """One fixed epoch per retained hand-imagery trial; independent 3-channel branch."""
    xs,ys=[],[];annotated=0;excluded=0
    for _,raw,starts,y,bad in runs(path,kind):
        hand=np.isin(y,[1,2]);annotated+=int(hand.sum())
        choose=hand&~bad
        offset=2.5 if kind=="a" else 3.5
        ends=starts[choose]+round(offset*RATE)+WINDOW
        inside=ends<=len(raw)
        if inside.any():
            x=epochs_at(raw,ends[inside],A_THREE if kind=="a" else np.arange(3))
            ok=quality(x)
            xs.append(x[ok]);ys.append(y[choose][inside][ok]-1)
            excluded+=int((~ok).sum())+int((~inside).sum())
        excluded+=int((hand&bad).sum())
    return np.concatenate(xs),np.concatenate(ys),annotated,excluded
