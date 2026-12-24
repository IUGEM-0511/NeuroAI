"""Independent ocular regression and conservative, offline command recovery.

Only EEG/EOG from explicitly instructed historical eye-action windows fit the
regression. EOG is never a direction feature. No target-date refitting.
"""
import numpy as np
from scipy.signal import butter, sosfilt
from . import state_trajectory as trajectory, delayed_intent as risk

GRID=(.60,.70,.80,.90)
# Limit subtraction energy and bandwidth; no zero-phase/acausal filtering.
GAIN=.75
MAX_ENERGY=.25

def windows(signal,starts,fs):
    signal=np.asarray(signal,float);starts=np.asarray(starts,int)
    if signal.ndim!=2 or starts.ndim!=1 or (starts<0).any() or (starts+fs>signal.shape[1]).any():
        raise ValueError("Invalid sample windows")
    return np.stack([signal[:,i:i+fs] for i in starts]) if len(starts) else np.empty((0,len(signal),fs))

def center(x):
    return x-x.mean(-1,keepdims=True)

def valid(x,e):
    return (np.isfinite(x).all((1,2)) & np.isfinite(e).all((1,2)) &
            (np.ptp(x,axis=-1).max(1)<=300) & (x.std(-1).min(1)>=.05) &
            (np.ptp(e,axis=-1).max(1)<=2200) & (e.std(-1).min(1)>=.01))

def predictor(e,fs):
    # Limit prediction to low-frequency ocular activity. Each window uses only
    # samples inside its causal observation interval, not future windows.
    return center(sosfilt(butter(3,8,fs=fs,output="sos"),center(e),axis=-1))

class OcularRegression:
    def __init__(self,fs=250):
        self.fs=fs;self.coef=None;self.n=0
    def fit(self,x,e):
        x,e=np.asarray(x,float),np.asarray(e,float)
        if x.ndim!=3 or e.ndim!=3 or e.shape!=(len(x),3,self.fs) or x.shape[-1]!=self.fs:
            raise ValueError("Expected matched historical physical EEG/EOG windows")
        q=valid(x,e);self.n=int(q.sum());self.coef=None
        if self.n<8:return self
        u=predictor(e[q],self.fs).transpose(0,2,1).reshape(-1,3)
        y=center(x[q]).transpose(0,2,1).reshape(-1,x.shape[1])
        # Normalize each physical EOG channel, ridge regularize correlated EOG.
        scale=np.maximum(np.sqrt(np.mean(u*u,axis=0)),.01);z=u/scale
        cov=z.T@z/len(z);cross=z.T@y/len(z)
        self.coef=np.linalg.solve(cov+.15*np.eye(3),cross)/scale[:,None]
        return self
    def correct(self,x,e):
        x,e=np.asarray(x,float),np.asarray(e,float)
        if x.ndim!=3 or e.shape!=(len(x),3,self.fs) or x.shape[-1]!=self.fs:
            raise ValueError("EEG/EOG shape mismatch")
        q=valid(x,e);out=x.copy();frac=np.full(len(x),np.nan)
        if self.coef is None:return out,np.zeros(len(x),bool),frac
        if self.coef.shape!=(3,x.shape[1]):raise ValueError("Montage mismatch")
        if q.any():
            u=predictor(e[q],self.fs)
            pred=GAIN*np.einsum("nek,ec->nck",u,self.coef)
            energy=np.sum(center(x[q])**2,axis=(1,2))
            pe=np.sum(pred**2,axis=(1,2))
            limiter=np.minimum(1,np.sqrt(MAX_ENERGY*energy/np.maximum(pe,1e-12)))
            pred*=limiter[:,None,None]
            out[q]=x[q]-pred
            frac[q]=np.sum(pred**2,axis=(1,2))/energy
        return out,q,frac

def power(x,fs,car=False):
    """Matched tapered powers (6–30 Hz), identical processing across arms."""
    n,c,_=x.shape;out=np.full((n,12,c),np.nan,np.float32)
    q=np.isfinite(x).all((1,2))&(np.ptp(x,axis=2).max(1)<=300)&(x.std(2).min(1)>=.05)
    if q.any():
        z=x[q]
        if car:z=z-z.mean(1,keepdims=True)
        taper=np.hanning(fs);freq=np.fft.rfftfreq(fs,1/fs)
        f=np.abs(np.fft.rfft(center(z)*taper,axis=-1))**2/(taper@taper)
        v=np.stack([f[:,:,(freq>=lo)&(freq<lo+2)].mean(2) for lo in range(6,30,2)],axis=1)
        if car:v=.95*v+.05*np.maximum(v.mean(2,keepdims=True),1e-8)
        out[q]=v
    return out

def recover(row,parent,selected,raw,corrected,valid_correction,threshold):
    """Only continue an original parent's episode prefix; never create a new
    episode, restart after failed evidence, flip direction or delete baseline."""
    parent=np.asarray(parent);selected=np.asarray(selected)
    if parent.shape!=selected.shape or not np.isin(parent,[0,1,2]).all() or not np.all((selected==0)|(selected==parent)):
        raise ValueError("Invalid parent/subset")
    if threshold is None:return selected.copy()
    raw_cmd=trajectory.commands(row,raw,threshold)
    corrected_cmd=trajectory.commands(row,corrected,threshold)
    if valid_correction.shape!=parent.shape:raise ValueError("Correction mask")
    out=selected.copy();alive=False
    for i,c in enumerate(parent):
        if c==0:alive=False;continue
        if i==0 or parent[i-1]!=c or row["tick"][i]!=row["tick"][i-1]+1:alive=True
        if selected[i]==c:
            if not alive:raise ValueError("Selected baseline not prefix")
            continue
        alive=bool(i>0 and alive and valid_correction[i] and valid_correction[i-1] and row["tick"][i]==row["tick"][i-1]+1 and raw_cmd[i]==c and corrected_cmd[i]==c)
        if alive:out[i]=c
    return out

def select(rows,bases,candidates,thresholds=GRID):
    audit=risk.RiskAudit(rows);base=audit.metric(bases);a=risk.totals(base);all_results=[]
    for th in thresholds:
        m=audit.metric(candidates(th));b=risk.totals(m);comparison=risk.compare(base,m)
        good=(comparison["no_increase"] and b["left_correct"]>=a["left_correct"] and b["right_correct"]>=a["right_correct"] and b["correct"]>a["correct"])
        all_results.append(dict(threshold=th,counts=b,comparison=comparison,pass_risk=bool(good)))
    allowed=[v for v in all_results if v["pass_risk"]]
    chosen=max(allowed,key=lambda v:(v["counts"]["correct"],v["threshold"]))["threshold"] if allowed else None
    return chosen,dict(base=a,candidates=all_results,selected=chosen)
