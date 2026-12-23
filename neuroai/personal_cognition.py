"""Personal cognitive reference and independent motion/direction evidence.

Research-only. Fit state-conditioned baselines on explicit onboarding data.
No test-task label enters feature transforms or command inference.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import personal_cognition_data as data

METHODS=("shared","rest_ref","multi_ref","personal")
NEGATIVE={0,4,5,6,7};POSITIVE={1,2,3}
STATE={"shin_a":(0,4),"cmx":(0,4,7),"proteus":(0,4,5,6)}
def selection(rows,domain,person):
    cal=("0imagery","1arithmetic") if domain=="shin_a" else ("01",) if domain=="cmx" else ("cal",)
    x=[r for r in rows if r["person"]==person and r["domain"]==domain and r["session"] in cal]
    a=[r for r in rows if r["person"]==person and r["domain"]==domain and r["session"] not in cal]
    if not x or not a:raise ValueError("Missing chronological split")
    return x,a
def labeled(rows):
    x=[];y=[]
    for r in rows:
        q=r["ok"]&np.isin(r["y"],list(NEGATIVE|POSITIVE))
        if q.any():x.append(r["x"][q]);y.append(r["y"][q])
    if not x:raise ValueError("No usable labeled onboarding")
    return np.concatenate(x),np.concatenate(y)
@dataclass
class Profile:
    states:tuple
    centers:np.ndarray
    scales:np.ndarray
    counts:tuple
    @classmethod
    def fit(cls,x,y,states,min_windows=8):
        x=np.asarray(x,float);y=np.asarray(y);states=tuple(states)
        if x.ndim!=2 or len(x)!=len(y) or not np.isfinite(x).all() or 0 not in states:raise ValueError("Invalid baseline")
        centers=[];scales=[];counts=[]
        for s in states:
            v=x[y==s]
            if len(v)<min_windows:raise ValueError("Insufficient state calibration")
            c=np.median(v,0);mad=np.median(np.abs(v-c),0)*1.4826
            centers.append(c);scales.append(np.maximum(mad,.15));counts.append(len(v))
        return cls(states,np.stack(centers),np.stack(scales),tuple(counts))
    def transform(self,x,mode):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=self.centers.shape[1] or not np.isfinite(x).all():raise ValueError("Invalid profile input")
        if mode=="shared":return x.copy()
        # Relative feature changes around actual per-person states.
        delta=np.clip((x[:,None,:]-self.centers[None,:,:])/self.scales[None,:,:],-8,8)
        rest=delta[:,self.states.index(0)]
        if mode=="rest_ref":return rest
        if mode not in ("multi_ref","personal"):raise ValueError("Unknown profile mode")
        # No true task label used: residual against closest calibrated nonmotor cloud.
        distances=np.sqrt(np.mean(delta**2,axis=-1));idx=np.argmin(distances,axis=1)
        closest=delta[np.arange(len(x)),idx]
        return np.concatenate([rest,closest,distances],1)
def spatial_indices(domain):
    if domain=="proteus":return np.arange(360)
    channels=data.SHIN if domain=="shin_a" else data.CMX;pair=data.PAIRS[domain]
    if domain=="shin_a":
        central=[i for i,k in enumerate(channels) if k.startswith(("FCC","CCP")) or k=="Cz"]
    else:central=[i for i,k in enumerate(channels) if k.startswith(("C","FC","CP"))]
    n=len(channels);p=len(pair);out=[]
    # Only mu and beta power from physical sensorimotor channels, and
    # central bilateral contrast / correlation. No frontal cognitive logits.
    for b in (1,2,3):
        out += [b*n+i for i in central]+[4*n+b*n+i for i in central]
        out += [8*n+b*p+i for i in range(4)]+[8*n+4*p+b*p+i for i in range(4)]
    return np.array(out,int)
def direction_features(x,profile,domain,mode):
    if domain=="proteus":raise ValueError("No left/right labels for generic PROTEUS MI")
    v=np.asarray(x,float)
    if mode!="shared":
        c=profile.centers[profile.states.index(0)];s=profile.scales[profile.states.index(0)]
        v=np.clip((v-c)/s,-8,8)
    return v[:,spatial_indices(domain)]
class Head:
    """Balanced by binary decision, original state, and subject."""
    def __init__(self,x,y,groups,direction=False):
        x=np.asarray(x,float);y=np.asarray(y);groups=np.asarray(groups)
        if direction:
            q=np.isin(y,[1,2]);x=x[q];groups=groups[q];y=y[q];target=(y==2).astype(int)
        else:target=np.isin(y,list(POSITIVE)).astype(int)
        if set(target)!={0,1} or not np.isfinite(x).all():raise ValueError("Both classes required")
        w=np.zeros(len(y))
        for b in (0,1):
            states=np.unique(y[target==b])
            for s in states:
                g=np.unique(groups[(target==b)&(y==s)])
                for p in g:
                    q=(target==b)&(y==s)&(groups==p);w[q]=.5/(len(states)*len(g)*q.sum())
        w*=len(y)
        self.scaler=StandardScaler().fit(x,sample_weight=w)
        self.model=LogisticRegression(C=.05,max_iter=500,random_state=43).fit(self.scaler.transform(x),target,sample_weight=w)
    def score(self,x):return self.model.predict_proba(self.scaler.transform(x))[:,1] if len(x) else np.empty(0)
def persisting(active,end,code=None):
    """Two consecutive same valid candidates, no future samples and no crossing gaps."""
    active=np.asarray(active,bool);end=np.asarray(end,float)
    if active.shape!=end.shape or active.ndim!=1 or not np.isfinite(end).all() or np.any(np.diff(end)<=0):raise ValueError("Invalid chronological evidence")
    out=np.zeros(len(active),bool)
    if len(out)>1:
        out[1:]=active[1:]&active[:-1]&np.isclose(np.diff(end),.5,atol=1e-6)
        if code is not None:
            code=np.asarray(code);out[1:]&=code[1:]==code[:-1]
    return out
def decisions(motion,direction,ok,end,threshold,confidence):
    m=np.asarray(motion,float);ok=np.asarray(ok,bool)
    if m.shape!=ok.shape or not (.0<=threshold<=1.01 and .5<=confidence<=1.01):raise ValueError("Invalid decision")
    active=persisting(ok&np.isfinite(m)&(m>=threshold)&(m<=1)&(m>=0),end)
    hand=np.full(len(m),-1,int)
    if direction is not None:
        p=np.asarray(direction,float)
        if p.shape!=m.shape:raise ValueError("Invalid direction shape")
        code=np.where(p>=.5,2,1);valid=active&np.isfinite(p)&(p>=0)&(p<=1)&(np.maximum(p,1-p)>=confidence)
        q=persisting(valid,end,code);hand[q]=code[q]
    return active,hand
def profiles(rows,domain):
    people=sorted({r["person"] for r in rows},key=lambda p:int(''.join(i for i in p if i.isdigit())))
    out={}
    for p in people:
        cal,audit=selection(rows,domain,p)
        try:
            x,y=labeled(cal);prof=Profile.fit(x,y,STATE[domain])
        except ValueError:prof=None
        out[p]=(prof,cal,audit)
    return out
def train(data_by_person,domain,people,method):
    feats=[];dirs=[];ys=[];gs=[]
    for p in people:
        prof,cal,audit=data_by_person[p]
        if prof is None and method!="shared":continue
        try:x,y=labeled(audit)
        except ValueError:continue
        feats.append(x if method=="shared" else prof.transform(x,method));ys.append(y);gs.extend([p]*len(y))
        if domain=="shin_a":dirs.append(direction_features(x,prof,domain,method))
    if len(feats)<2:raise ValueError("Insufficient training participants")
    y=np.concatenate(ys);g=np.asarray(gs);m=Head(np.concatenate(feats),y,g)
    direction=Head(np.concatenate(dirs),y,g,True) if dirs else None
    return m,direction
def predict(data_by_person,domain,people,method,heads):
    out=[];m,direction=heads
    for p in people:
        prof,cal,audit=data_by_person[p];local=None;local_dir=None
        if prof is not None and method=="personal":
            x,y=labeled(cal);g=np.full(len(y),p)
            try:local=Head(prof.transform(x,method),y,g)
            except ValueError:pass
            if direction is not None:
                try:local_dir=Head(direction_features(x,prof,domain,method),y,g,True)
                except ValueError:pass
        for r in audit:
            ok=r["ok"].copy();a=np.full(len(ok),np.nan);d=np.full(len(ok),np.nan) if direction is not None else None
            if prof is None and method!="shared":ok[:]=False
            if ok.any():
                x=r["x"][ok];v=x if method=="shared" else prof.transform(x,method);a[ok]=m.score(v)
                if local is not None:a[ok]=.6*a[ok]+.4*local.score(v)
                if direction is not None:
                    v=direction_features(x,prof,domain,method);d[ok]=direction.score(v)
                    if local_dir is not None:d[ok]=.6*d[ok]+.4*local_dir.score(v)
            out.append(dict(person=p,task=r["task"],session=r["session"],domain=domain,y=r["y"],trial=r["trial"],on=r["on"],end=r["end"],ok=ok,motion=a,direction=d,profile_ready=prof is not None))
    return out
