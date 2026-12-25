"""Independent optical event evidence and verified EEG-clock alignment.

Tobii short bilateral tracking loss is a *blink proxy*, not eyelid video truth.
Horizontal/vertical events are directionally consistent, device-detected
saccades. Author-supplied blink peaks are audited separately, never labels for
the optical classifier. Offline analysis, no live control.
"""
import numpy as np
from dataclasses import dataclass
CLASSES=("clean","blink","horizontal","vertical")
UNKNOWN=-1
@dataclass(frozen=True)
class Event:
    kind:int
    start:float
    end:float
    @property
    def anchor(self):
        return (self.start+self.end)/2 if self.kind==1 else self.start

def clock(tobii, eeg, max_error=.025):
    """Alternating-anchor independent check before final affine alignment.
    No waveform-driven alignment or extrapolation outside anchor support."""
    u,v=np.asarray(tobii,float),np.asarray(eeg,float)
    if u.shape!=v.shape or u.ndim!=1 or len(u)<16 or not np.isfinite(u).all() or not np.isfinite(v).all() or np.any(np.diff(u)<=0) or np.any(np.diff(v)<=0):raise ValueError("Insufficient ordered clock anchors")
    p=np.polyfit(u[::2],v[::2],1);err=abs(np.polyval(p,u[1::2])-v[1::2]);q=np.polyfit(u[1::2],v[1::2],1);err2=abs(np.polyval(q,u[::2])-v[::2])
    p=np.polyfit(u,v,1);mx=max(err.max(),err2.max())
    if not .998<=p[0]<=1.002 or mx>max_error:raise ValueError(f"Clock mismatch: {mx*1000:.2f} ms")
    return p,dict(anchors=len(u),scale=float(p[0]),offset_s=float(p[1]),held_anchor_max_ms=float(mx*1000),held_anchor_median_ms=float(np.median(np.r_[err,err2])*1000),support=[float(v[0]),float(v[-1])])
def runs(mask):
    z=np.diff(np.r_[False,np.asarray(mask,bool),False].astype(int));return zip(np.flatnonzero(z==1),np.flatnonzero(z==-1),strict=True)
def extract(t,gaze,valid,saccade,bilateral_lost):
    """All times in seconds on EEG clock. Labels depend on optical channels only.
    Unknown/ambiguous events are retained as exclusion intervals."""
    t,gaze,valid,saccade,bilateral_lost=map(np.asarray,(t,gaze,valid,saccade,bilateral_lost))
    if t.ndim!=1 or gaze.shape!=(len(t),2,2) or valid.shape!=(len(t),2) or saccade.shape!=t.shape or bilateral_lost.shape!=t.shape or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError("Optical sample clock/shape")
    both=valid.all(1)&np.isfinite(gaze).all((1,2));events=[]
    def flank(a,b):
        l0,l1=np.searchsorted(t,[a-.08,a-.01]);r0,r1=np.searchsorted(t,[b+.01,b+.08]);left=both[l0:l1];right=both[r0:r1]
        if min(left.sum(),right.sum())<10 or min(left.mean(),right.mean())<.80:return None
        return np.median(gaze[r0:r1][right],0)-np.median(gaze[l0:l1][left],0)
    for i,j in runs(bilateral_lost):
        if i==0 or j==len(t):continue
        a,b=t[i],t[j];d=b-a
        if d<.035:continue
        if .060<=d<=.400 and flank(a,b) is not None and np.max(np.diff(t[i-1:j+1]))<=.02:
            events.append(Event(1,float(a),float(b)))
        else:events.append(Event(-1,float(a),float(b)))
    # Device-detected saccades, with independent binocular displacement sign.
    idx=np.flatnonzero(np.isfinite(saccade)&(saccade>0))
    for block in np.split(idx,np.flatnonzero((np.diff(idx)!=1)|(np.diff(saccade[idx])!=0))+1) if len(idx) else ():
        if len(block)<3:continue
        i,j=block[0],block[-1];a,b=t[i],t[j];d=b-a
        if d<.010:continue
        if any(v.kind==1 and v.start-.05<=b and v.end+.05>=a for v in events):continue
        v=flank(a,b);kind=-1
        if v is not None and np.all(np.linalg.norm(v,axis=1)<15):continue # confidently small motion, not target saccade
        if d<=.180 and v is not None and both[block].mean()>=.75 and np.max(np.diff(t[block]))<=.02:
            # Fixed pixel and axis-dominance criteria, both eyes same sign.
            for axis,key in ((0,2),(1,3)):
                w=v[:,axis];other=v[:,1-axis]
                if np.all(abs(w)>=20) and np.sign(w[0])==np.sign(w[1]) and np.all(abs(w)>=1.8*np.maximum(abs(other),1)):
                    kind=key
        events.append(Event(kind,float(a),float(b)))
    return sorted(events,key=lambda e:(e.start,e.end))
def windows(starts,fs,t,valid,events,support):
    """Positive events must be fully inside the observed interval including
    optical flanks. Ambiguous/missing windows remain unknown, never clean.
    A smooth, type-specific temporal mask does not extend into future windows."""
    starts,t,valid=np.asarray(starts),np.asarray(t,float),np.asarray(valid,bool)
    y=np.full(len(starts),UNKNOWN,int);mask=np.zeros((len(starts),fs));counts=np.zeros(len(starts),int)
    for i,s in enumerate(starts):
        a=float(s/fs);b=a+1
        if a<support[0] or b>support[1]:continue
        lo,hi=np.searchsorted(t,[a,b]);tt=t[lo:hi]
        if len(tt)<200 or tt[0]-a>.025 or b-tt[-1]>.025 or np.max(np.diff(tt),initial=0)>.025:continue
        cov=valid[lo:hi].mean()
        relevant=[v for v in events if v.start<b+.15 and v.end>a-.15]
        inside=[v for v in relevant if v.start>=a+.08 and v.end<=b-.08 and v.kind>0]
        if not relevant and cov>=.90:y[i]=0;continue
        if not inside or len(relevant)!=len(inside) or len(set(v.kind for v in inside))!=1:continue
        k=inside[0].kind
        if cov<(.60 if k==1 else .85):continue
        y[i]=k;counts[i]=len(inside);grid=a+np.arange(fs)/fs
        for v in inside:
            width=.15
            g=np.minimum(np.clip((grid-(v.start-width))/width,0,1),np.clip(((v.end+.25)-grid)/.25,0,1))
            mask[i]=np.maximum(mask[i],g)
    return y,mask,counts
def match_peaks(events,peaks,tolerance=.15):
    """One-to-one secondary peak concordance; not independent blink truth."""
    a=np.array([v.anchor for v in events if v.kind==1]);b=np.asarray(peaks,float)
    edges=sorted((abs(x-y),i,j) for i,x in enumerate(a) for j,y in enumerate(b) if abs(x-y)<=tolerance)
    used=set();target=set();delta=[]
    for _,i,j in edges:
        if i in used or j in target:continue
        used.add(i);target.add(j);delta.append(float(b[j]-a[i]))
    return dict(optical_proxies=len(a),author_peaks=len(b),matched=len(delta),median_signed_ms=float(np.median(delta)*1000) if delta else None,median_abs_ms=float(np.median(abs(np.asarray(delta)))*1000) if delta else None)
