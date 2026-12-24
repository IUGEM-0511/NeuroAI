"""Relative EEG context and independent ocular artifact veto, offline only."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import state_drift as d, state_trajectory as t, delayed_intent as old

STATES=d.STATES
TEMPS=d.TEMPS
ROUTE_GRID=(.60,.65,.70,.75,.80,.85,.90,.95)
VETO_GRID=(.65,.75,.85,.95)

def spectral_context(power,relative=True):
    """Shape is invariant to positive per-channel power scaling (relative arm).
    Same eight summaries for matched absolute/relative comparison."""
    a=np.asarray(power,float)
    if a.ndim!=3 or a.shape[1]!=12:raise ValueError("spectral format")
    out=np.full((len(a),8),np.nan);q=np.isfinite(a).all((1,2))&(a>=0).all((1,2))&(a.sum(1)>0).all(1)
    p=a[q];p=p/p.sum(1,keepdims=True) if relative else p
    v=np.log(np.maximum(p[:,1:3].mean(1),np.finfo(float).tiny))
    b=np.log(np.maximum(p[:,5:9].mean(1),np.finfo(float).tiny))
    th=np.log(np.maximum(p[:,0],np.finfo(float).tiny))
    lo=np.log(np.maximum(p[:,1],np.finfo(float).tiny));hi=np.log(np.maximum(p[:,2],np.finfo(float).tiny))
    out[q]=np.stack((v.mean(1),(v-b).mean(1),(v-th).mean(1),(lo-hi).mean(1),v.std(1),b.mean(1),th.mean(1),(v-b).std(1)),axis=1)
    return out

def collect(rows,key):
    x=[];y=[];groups=[]
    for r in rows:
        if r.get("state") not in STATES:continue
        v=np.asarray(r[key]);q=np.isfinite(v).all(1)&(r["tick"]%4==0)
        ix=np.flatnonzero(q)
        if len(ix)<12:continue
        # cap any one historical cell so a long block cannot dominate
        ix=ix[np.linspace(0,len(ix)-1,min(60,len(ix))).astype(int)]
        x.extend(v[ix]);y.extend([STATES.index(r["state"])]*len(ix));groups.extend([r["session"]]*len(ix))
    return np.asarray(x,float).reshape(-1,8 if key.startswith("ctx") else 9),np.asarray(y,int),np.asarray(groups,int)

def stable_weights(x,y,g):
    """Historical class separation versus within-class across-session drift.
    Downweight unstable coordinates rather than selecting from held data."""
    if len(np.unique(g))<2:return np.ones(x.shape[1])
    med,scale=t.robust(x);z=(x-med)/scale
    centers=[];shifts=[]
    for k in np.unique(y):
        a=np.stack([np.median(z[(y==k)&(g==s)],axis=0) for s in np.unique(g) if np.any((y==k)&(g==s))])
        centers.append(np.median(a,axis=0))
        shifts.append(np.max(np.abs(a-np.median(a,axis=0)),axis=0))
    separation=np.std(np.stack(centers),axis=0)
    shift=np.max(np.stack(shifts),axis=0)
    return np.clip((.5+separation)/(.5+separation+shift),.25,1.)

def balanced(y,g):
    w=np.zeros(len(y),float)
    for c in np.unique(y):
        ss=np.unique(g[y==c])
        for s in ss:
            q=(y==c)&(g==s);w[q]=1/(len(ss)*q.sum())
    return w*len(w)/w.sum()

def fit_binary(x,y,g,weight):
    if len(np.unique(y))!=2:raise ValueError("Missing binary class")
    w=balanced(y,g);scale=StandardScaler().fit(x,sample_weight=w);a=scale.transform(x)*weight
    model=LogisticRegression(C=.2,max_iter=500).fit(a,y,sample_weight=w)
    return scale,model,weight

def pred(head,x):
    scale,model,w=head
    return model.decision_function(scale.transform(x)*w)

def robust_temperature(logit,y,g,robust=True):
    """Minimax class-balanced NLL across historical calibration sessions.
    No target session logits are accepted by the benchmark's fitting path."""
    if set(y)!={0,1}:raise ValueError("Calibration classes")
    def risk(T):
        loss=np.logaddexp(0,logit/T)-y*logit/T
        vals=[float(np.average(loss[g==s],weights=balanced(y[g==s],g[g==s]))) for s in np.unique(g)]
        return max(vals) if robust else float(np.average(loss,weights=balanced(y,g)))
    return min(TEMPS,key=lambda T:(risk(T),abs(T-1)))

def consecutive_indices(r,q,lag=8):
    if len(q)<=lag:return np.empty(0,int)
    valid=t.consecutive(q,r["tick"],lag-1)
    return np.flatnonzero(np.r_[False,valid[:-1]]&np.r_[False,np.diff(r["tick"])==1]&(np.arange(len(q))>=lag))

class Context:
    """EEG alone: EO/EC and known-vs-trained unknown proxy are separate heads."""
    def __init__(self,ref,cal,key="ctx_rel",stable=True,robust=True):
        self.key=key;self.available=False;self.threshold=1.01;self.temps=None;self.radii={};self.threshold_audit=[]
        x,y,g=collect(ref,key);v,z,h=collect(cal,key)
        self.fit_n=len(y);self.cal_n=len(z);self.sessions=sorted(set(map(int,g)))
        if set(y)!={0,1,2} or set(z)!={0,1,2}:return
        w=stable_weights(x,y,g) if stable else np.ones(8);self.weights=w
        k=y<2;j=z<2
        self.state=fit_binary(x[k],y[k],g[k],w)
        self.known=fit_binary(x,(y<2).astype(int),g,w)
        self.temps=(robust_temperature(pred(self.state,v[j]),z[j],h[j],robust),
            robust_temperature(pred(self.known,v),(z<2).astype(int),h,robust))
        for c in (0,1):
            med,scale=t.robust(x[y==c]);dist=d.distance(v[z==c],med,scale)
            self.radii[c]=(med,scale,float(np.clip(np.quantile(dist,.95),1,6)))
        self.available=True
        # Select coverage at fixed historical false-routing limits, independently
        # in each historical calibration session. No target labels or adaptation.
        best=None
        for th in ROUTE_GRID:
            by={}
            for r in cal:
                if r["state"] not in STATES:continue
                c=STATES.index(r["state"]);p=self.route(r,th);ix=r["tick"]%4==0
                key=(r["session"],c);a=by.setdefault(key,[0,0,0]);a[0]+=int(ix.sum())
                a[1]+=int((ix&(p>=0)&(p!=c)).sum()) if c<2 else int((ix&(p>=0)).sum())
                a[2]+=int((ix&(p==c)).sum()) if c<2 else 0
            good=all(a[1]<=.02*a[0] if k[1]<2 else a[1]<=.01*a[0] for k,a in by.items())
            correct=sum(a[2] for a in by.values())
            self.threshold_audit.append(dict(threshold=th,pass_risk=bool(good),correct=correct))
            if good and correct>0:
                rank=(correct,th)
                if best is None or rank>best:best=rank
        if best is not None:self.threshold=float(best[1])

    def probability(self,r,calibrated=True):
        v=np.asarray(r[self.key]);q=np.isfinite(v).all(1);p=np.full((len(v),3),np.nan)
        if self.available and q.any():
            a,b=self.temps if calibrated else (1.,1.)
            ec=expit(pred(self.state,v[q])/a);known=expit(pred(self.known,v[q])/b)
            p[q]=np.column_stack((known*(1-ec),known*ec,1-known))
        return p

    def route(self,r,threshold=None):
        p=self.probability(r);v=r[self.key];q=np.isfinite(p).all(1);out=np.full(len(q),-1,int)
        if not self.available:return out
        th=self.threshold if threshold is None else threshold
        ix=consecutive_indices(r,q);label=np.full(len(q),-1,int);label[q]=p[q].argmax(1)
        for c,(med,scale,rad) in self.radii.items():
            ii=ix[(label[ix-4]==c)&(label[ix-8]==c)]
            if not len(ii):continue
            snaps=np.stack([v[ii-k] for k in (4,8)],axis=1)
            near=(d.distance(snaps,med,scale)<=rad).all(1)
            prob=np.stack([p[ii-k,c] for k in (4,8)],axis=1)
            out[ii[near&(prob>=th).all(1)]]=c
        return out

class EyeArtifact:
    """Separate EOG artifact-only head; never provides a direction or state class."""
    def __init__(self,ref,cal):
        x,y,g=collect(ref,"eye");v,z,h=collect(cal,"eye")
        self.available=set(y)=={0,1,2} and set(z)=={0,1,2}
        self.temperature=None
        if self.available:
            self.head=fit_binary(x,(y==2).astype(int),g,np.ones(9))
            self.temperature=robust_temperature(pred(self.head,v),(z==2).astype(int),h)
    def score(self,r):
        x=r["eye"];q=np.isfinite(x).all(1);out=np.full(len(x),np.nan)
        if self.available and q.any():out[q]=expit(pred(self.head,x[q])/self.temperature)
        return out

def prefix_veto(r,base,prob,threshold):
    """Artifact evidence suppresses at most an existing episode suffix; no addition,
    split/restart or direction flip. Missing EOG does not authorize a new output."""
    base=np.asarray(base);p=np.asarray(prob,float)
    if base.shape!=p.shape or not np.isin(base,[0,1,2]).all():raise ValueError("Command shape")
    if threshold is None:return base.copy()
    out=np.zeros_like(base);alive=False
    for i,c in enumerate(base):
        if c==0:alive=False;continue
        if i==0 or c!=base[i-1] or r["tick"][i]!=r["tick"][i-1]+1:alive=True
        alive=bool(alive and np.isfinite(p[i]) and p[i]<threshold)
        if alive:out[i]=c
    return out

def improvement(base,new):
    a,b=old.totals(base),old.totals(new)
    risk=old.compare(base,new)["no_increase"]
    return bool(risk and b["left_correct"]>=a["left_correct"] and b["right_correct"]>=a["right_correct"] and
        any(b[k]<a[k] for k in ("wrong","false_trials","false_episodes")))

def select_gate(rows,base,eye,thresholds):
    a=old.RiskAudit(rows);bm=a.metric(base);choices=[]
    for th in thresholds:
        seq=[prefix_veto(r,b,p,th) for r,b,p in zip(rows,base,eye,strict=True)]
        nm=a.metric(seq);choices.append(dict(threshold=th,counts=old.totals(nm),relative=old.compare(bm,nm),gain=improvement(bm,nm)))
    good=[c for c in choices if c["gain"]]
    best=min(good,key=lambda c:(c["counts"]["false_episodes"],c["counts"]["wrong"],c["counts"]["false_trials"],-c["threshold"]))["threshold"] if good else None
    return best,dict(base=old.totals(bm),candidates=choices,selected=best)
