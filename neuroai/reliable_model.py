"""v0.7 intent fusion and release-to-rearm command policy."""
import itertools
import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import balanced_accuracy_score
from .command_model import (matpow,geometric_features,fit_linear,linear_probs,sub)


def spatial_fit(cov,y):
    result=[]
    for b in range(cov.shape[1]):
        filters=[]
        for k in range(1,5):
            a=cov[y==k,b].mean(0);z=cov[y!=k,b].mean(0)
            val,vec=eigh(a.astype(float),(a+z).astype(float))
            filters.extend([vec[:,0],vec[:,-1]])
        result.append(filters)
    return np.asarray(result)


def spatial_features(f,filters):
    var=np.einsum("bfc,nbcd,bfd->nbf",filters,f[0],filters,optimize=True)
    return np.concatenate([np.log(np.maximum(var,1e-9)).reshape(len(var),-1),f[1]],axis=1)


def fit_reliable(f,y):
    """y=1..4 stable imagery; 0 or -1 explicitly nonactionable training proxy."""
    y=np.asarray(y);a=y>0
    if set(y[a])!={1,2,3,4} or not (~a).any():
        raise ValueError("Require all imagery classes and nonactionable windows.")
    ref=matpow(f[0].mean(0),-.5)
    z=geometric_features(f,ref)
    gate=fit_linear(z,a.astype(int),.015)
    active=sub(f,a)
    intent_ref=matpow(active[0].mean(0),-.5)
    tangent=fit_linear(geometric_features(active,intent_ref),y[a],.03)
    filters=spatial_fit(active[0],y[a])
    csp=fit_linear(spatial_features(active,filters),y[a],.15)
    return {"reference":ref,"gate":gate,"intent_reference":intent_ref,"tangent":tangent,
            "spatial_filters":filters,"csp":csp}


def component_probs(f,model):
    act=linear_probs(geometric_features(f,model["reference"]),model["gate"])[:,1]
    tangent=linear_probs(geometric_features(f,model["intent_reference"]),model["tangent"])
    csp=linear_probs(spatial_features(f,model["spatial_filters"]),model["csp"])
    return act,tangent,csp


def predict_reliable(f,model,weight):
    a,t,c=component_probs(f,model)
    i=weight*t+(1-weight)*c
    return np.column_stack((1-a,a[:,None]*i)),a,i


def select_fusion(records):
    """Select only from held-out T runs, mean of per-person active BA."""
    scores={}
    for w in (0.,.25,.5,.75,1.):
        vals=[]
        for r in records:
            mask=r["truth"]>0
            if mask.any():
                p=w*r["tangent"]+(1-w)*r["csp"]
                vals.append(balanced_accuracy_score(r["truth"][mask],p[mask].argmax(1)+1))
        scores[str(w)]=float(np.mean(vals))
    w=max(scores,key=scores.get)
    return float(w),scores


class ReleaseGate:
    """At most one event until two low-activity windows rearm the interface."""
    def __init__(self,policy):
        self.p=dict(policy)
        if (not 0<=self.p["release"]<self.p["active"]<=1 or
            not 0<=self.p["intent"]<=1 or not 0<=self.p["margin"]<=1 or
            self.p["dwell"]<1 or self.p["release_windows"]<1 or self.p["cooldown"]<0):
            raise ValueError("Invalid policy.")
        self.reset()

    def reset(self):
        self.pending=0;self.count=0;self.wait=0;self.armed=True;self.low=0

    def step_candidate(self,candidate,low,valid=True):
        if not valid:
            self.pending=0;self.count=0;self.low=0
            self.wait=max(0,self.wait-1);return 0
        if low:self.low+=1
        else:self.low=0
        if self.low>=self.p["release_windows"]:self.armed=True
        if self.wait:
            self.wait-=1;self.pending=0;self.count=0;return 0
        if not self.armed or candidate==0:
            self.pending=0;self.count=0;return 0
        if candidate==self.pending:self.count+=1
        else:self.pending=candidate;self.count=1
        if self.count>=self.p["dwell"]:
            self.armed=False;self.low=0;self.wait=self.p["cooldown"]
            self.pending=0;self.count=0;return int(candidate)
        return 0

    def step(self,active,intent,valid=True):
        intent=np.asarray(intent)
        if (not valid or intent.shape!=(4,) or not np.isfinite(active) or
                not np.isfinite(intent).all()):return self.step_candidate(0,False,False)
        ix=int(intent.argmax());margin=float(intent[ix]-np.partition(intent,-2)[-2])
        candidate=ix+1 if active>=self.p["active"] and intent[ix]>=self.p["intent"] and margin>=self.p["margin"] else 0
        return self.step_candidate(candidate,active<=self.p["release"],True)


def run_policy(a,i,ok,policy):
    gate=ReleaseGate(policy)
    top=i.argmax(1);mx=i.max(1);margin=mx-np.partition(i,-2,axis=1)[:,-2]
    candidate=np.where((a>=policy["active"])&(mx>=policy["intent"])&(margin>=policy["margin"])&ok,top+1,0)
    commands=np.array([gate.step_candidate(int(c),bool(low),bool(v))
                       for c,low,v in zip(candidate,a<=policy["release"],ok)])
    return commands,candidate


def select_policy(records,weight):
    """Grid on T validation only; reward correct active events, constrain false events."""
    prepared=[]
    for r in records:
        i=weight*r["tangent"]+(1-weight)*r["csp"]
        prepared.append((r["active"],i,r["ok"],r["truth"]))
    best=None;grid=0
    for active,intent,margin,dwell,release in itertools.product((.5,.65,.8,.9),(.4,.5,.6),(.05,.15),(2,3),(.25,.35)):
        p={"active":active,"intent":intent,"margin":margin,"dwell":dwell,"release":release,
           "release_windows":2,"cooldown":3}
        sums=np.zeros(8,dtype=int)
        for a,i,ok,y in prepared:
            code,_=run_policy(a,i,ok,p)
            for k,mask in enumerate((y==0,y==-1,y==-2,y>0)):
                sums[2*k]+=int(mask.sum())
                sums[2*k+1]+=int((mask&(code>0)&((code==y) if k==3 else True)).sum())
        ratios=sums[1::2]/np.maximum(sums[::2],1)
        idle,transition,rest,success=map(float,ratios)
        # Minimize violations first. Rest is a separate lab baseline proxy.
        excess=max(idle-.01,0)+max(transition-.02,0)+max(rest-.005,0)
        rank=(-excess,success,-(idle+transition+rest))
        grid+=1
        if best is None or rank>best[0]:
            best=(rank,p.copy(),{"idle_event_rate":idle,"transition_event_rate":transition,
                                 "rest_event_rate":rest,"correct_active_event_rate":success,
                                 "constraints_met":bool(excess==0)})
    return best[1],best[2],grid
