"""Historical-only posterior novelty and date-drift diagnostics; offline, no actuation."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
from . import cognitive_safety as s, state_trajectory as t, delayed_intent as old

STATES=("eo","ec",s.UNKNOWN)
MIN=12
TEMPS=(.5,.75,1.,1.5,2.,3.,4.)
GRID=(.60,.65,.70,.75,.80,.85,.90,.95)
def samples(rows):
    data=[]
    for r in rows:
        v,q=s.inputs(r)
        if len(q) and q.mean()>=.5:data.extend(v[q&(r["tick"]%4==0)])
    return np.asarray(data,float).reshape(-1,8)

def temperature(logits,y):
    """Historical held-out calibration; deterministic fixed grid, binary NLL."""
    logits=np.asarray(logits,float);y=np.asarray(y,float)
    if logits.shape!=y.shape or not len(y) or not np.isfinite(logits).all() or set(y)!={0,1}:raise ValueError("Calibration classes")
    return min(TEMPS,key=lambda z:(float(np.mean(np.logaddexp(0,logits/z)-y*logits/z)),abs(z-1)))

def head(a,b):
    x=np.vstack((a,b));y=np.repeat([0,1],[len(a),len(b)])
    scale=StandardScaler().fit(x)
    model=LogisticRegression(C=.2,class_weight="balanced",max_iter=500).fit(scale.transform(x),y)
    return scale,model
def logits(h,x):return h[1].decision_function(h[0].transform(x))
def distance(a,med,scale):return np.sqrt(np.mean(((a-med)/scale)**2,axis=-1))

class DriftRouter:
    """EO/EC head independent of known-vs-ocular head. Novelty radius and
    temporal drift limit are fit/calibrated on date 1 only. Ocular is a proxy
    for unknown, not exhaustive unknown-state training."""
    def __init__(self,references,calibration):
        f={k:samples(references.get(k,[])) for k in STATES}
        c={k:samples(calibration.get(k,[])) for k in STATES}
        self.counts={k:[len(f[k]),len(c[k])] for k in STATES};self.available=False
        self.stats={};self.temps=None
        if any(min(self.counts[k])<MIN for k in STATES):return
        self.state=head(f["eo"],f["ec"])
        self.known=head(f[s.UNKNOWN],np.vstack((f["eo"],f["ec"])))
        eo,ec,u=(c[k] for k in STATES)
        self.temps=(temperature(logits(self.state,np.vstack((eo,ec))),np.repeat([0,1],[len(eo),len(ec)])),
                    temperature(logits(self.known,np.vstack((u,eo,ec))),np.repeat([0,1],[len(u),len(eo)+len(ec)])))
        for k in STATES[:2]:
            med,scale=t.robust(f[k])
            radius=float(np.clip(np.quantile(distance(c[k],med,scale),.95),1.,4.))
            # Median of 3 contiguous nonoverlapping posterior snapshots, not
            # future or current samples; calibrate within each original row.
            ds=[]
            for r in calibration[k]:
                v,q=s.inputs(r);valid=t.consecutive(q,r["tick"],8);ix=np.flatnonzero(valid&(r["tick"]%4==0))
                if len(ix):ds.extend(distance(np.median(np.stack([v[ix-j] for j in (0,4,8)]),axis=0),med,scale))
            if not ds:return
            drift=float(np.clip(np.quantile(ds,.90),.75,3.))
            self.stats[k]=(med,scale,radius,drift)
        self.available=True

    def probabilities(self,r,calibrated=True):
        v,q=s.inputs(r);out=np.full((len(q),3),np.nan)
        if not self.available or not q.any():return out
        a,b=self.temps if calibrated else (1.,1.)
        ec=expit(logits(self.state,v[q])/a);known=expit(logits(self.known,v[q])/b)
        out[q]=np.column_stack((known*(1-ec),known*ec,1-known))
        return out

    def inspect(self,r):
        """Decision exclusively from past 3 nonoverlapping 1s windows.
        Unknown/gaps/artifacts never authorize recovery. Drift is a separate
        diagnostic even for snapshots that individually pass novelty checks."""
        v,q=s.inputs(r);n=len(q);decision=np.full(n,s.UNKNOWN,dtype="U20")
        drift=np.zeros(n,bool);ready=np.zeros(n,bool)
        if not self.available or n<=12:return decision,drift,ready
        p=self.probabilities(r);label=np.full(n,-1,int);label[q]=p[q].argmax(1)
        # Exclude current sample even from quality history.
        valid=t.consecutive(q,r["tick"],11)
        ix=np.flatnonzero(np.r_[False,valid[:-1]] & np.r_[False,np.diff(r["tick"])==1]);ix=ix[ix>=12]
        for k,(med,scale,radius,limit) in self.stats.items():
            j=STATES.index(k)
            same=np.logical_and.reduce([label[ix-l]==j for l in (4,8,12)])
            ii=ix[same];ready[ii]=True
            snaps=np.stack([v[ii-l] for l in (4,8,12)],axis=1)
            shift=distance(np.median(snaps,axis=1),med,scale)>limit;drift[ii]=shift
            near=(distance(snaps,med,scale)<=radius).all(1)
            prob=np.stack([p[ii-l,j] for l in (4,8,12)],axis=1)
            good=(prob>=.64).all(1)&near&~shift
            # .64 joint implies neither component may be below .64;
            # explicitly require calibrated known >=.80 and state >=.80.
            known=np.stack([1-p[ii-l,2] for l in (4,8,12)],axis=1)
            good&=(known>=.80).all(1)&(prob/np.maximum(known,1e-12)>=.80).all(1)
            decision[ii[good]]=k
        return decision,drift,ready
    def decisions(self,r):return self.inspect(r)[0]

def probability_metrics(p,y):
    p=np.asarray(p,float);y=np.asarray(y,int);q=np.isfinite(p).all(1);p=p[q];y=y[q]
    if not len(y):return dict(n=0,nll=None,brier=None,ece=None,accuracy=None)
    top=p.max(1);correct=p.argmax(1)==y
    bins=np.minimum((top*10).astype(int),9)
    ece=sum(float((bins==b).mean())*abs(float(top[bins==b].mean())-float(correct[bins==b].mean())) for b in np.unique(bins))
    return dict(n=len(y),nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean()),brier=float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),ece=ece,accuracy=float(correct.mean()))

def recover(r,parent,base,pooled,routed,state,threshold):
    """Add only the longer corroborated prefix of the original same-direction
    parent episode. Never create a new direction or restart after rejection."""
    if threshold is None:return base.copy()
    candidate=s.veto_only(r,parent,pooled,routed,state,threshold)
    if not np.all((base==0)|(base==parent)):raise ValueError("Invalid baseline")
    return np.where(base!=0,base,candidate)

def net_gain(base,new):
    a,b=old.totals(base),old.totals(new)
    return (old.compare(base,new)["no_increase"] and b["correct"]>a["correct"]
            and b["right_correct"]>=a["right_correct"]
            and b["correct"]-b["right_correct"]>=a["correct"]-a["right_correct"])
