"""Independent spatial and effector-specific evidence, chronological risk gate.

Offline research only. Models use common EEG references and data: distinct
features/estimators are not proof of statistical or biological independence.
"""
import itertools
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from . import delayed_intent as old
from . import delayed_intent_data as d
from . import cue_decoupling as prior

# Neither C3/C4 nor v4.6's two focal contrasts enters the new side head.
PAIRS=((1,5),(2,4),(6,12),(8,10),(13,17),(14,16))
MIDLINE=(3,9,15)
SPATIAL=tuple(sorted({i for u in PAIRS for i in u}))
GRID=tuple(itertools.product((.55,.65,.75),(.0,.10,.20),(.55,.65,.75)))
FIXED=(.55,.10,.55)
HAND_MIN=.35
CONFLICT=.65

def spatial_direction(x):
    # Surrounding electrode paired differences: Mu, low beta, high beta.
    return np.concatenate([x[:,l,2:]-x[:,r,2:] for l,r in PAIRS],axis=1)

def effector_features(x):
    lat=x[:,SPATIAL,2:];mid=x[:,MIDLINE,2:]
    left=x[:,[a for a,_ in PAIRS],2:].mean(1)
    right=x[:,[b for _,b in PAIRS],2:].mean(1)
    med=mid.mean(1)
    return np.concatenate([lat.reshape(len(x),-1),mid.reshape(len(x),-1),med-(left+right)/2,left-right],axis=1)

def foot_features(x):
    mid=x[:,MIDLINE,2:]
    left=x[:,[a for a,_ in PAIRS],2:];right=x[:,[b for _,b in PAIRS],2:]
    # Foot-versus-right-hand pairwise evidence: midline versus hemispheres.
    return np.concatenate([mid.reshape(len(x),-1),mid.mean(1)-left.mean(1),mid.mean(1)-right.mean(1),left.mean(1)-right.mean(1)],axis=1)

def trial_samples(rows,cap=60):
    """One vector per training trial; deterministic subject/class cap.
    No early cue phase for hand direction/effector training.
    """
    samples={}
    for r in rows:
        q=r["ok"]&(r["phase"]!=d.EARLY)
        for c in np.unique(r["y"][q]):
            for t in np.unique(r["trial"][q&(r["y"]==c)]):
                i=q&(r["y"]==c)&(r["trial"]==t)
                if i.any():
                    label=int(c) if c in (1,2,3,4) else 0
                    samples.setdefault((r["person"],label),[]).append(r["x"][i].mean(0))
    xx=[];yy=[];gg=[]
    for (p,c),z in sorted(samples.items()):
        ix=np.linspace(0,len(z)-1,min(cap,len(z))).astype(int)
        xx.extend(z[i] for i in ix);yy.extend([c]*len(ix));gg.extend([p]*len(ix))
    if not xx:raise ValueError("No training samples")
    return np.stack(xx),np.asarray(yy),np.asarray(gg)

class Heads:
    def __init__(self,rows):
        x,y,g=trial_samples(rows)
        if not {0,1,2,3}.issubset(set(y)):raise ValueError("Missing effector classes")
        h=np.isin(y,[1,2]);f=np.isin(y,[2,3])
        if min((y==c).sum() for c in (0,1,2,3))<5:raise ValueError("Too few labeled trials")
        self.direction=LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto",priors=[.5,.5]).fit(spatial_direction(x[h]),y[h])
        self.effector=RandomForestClassifier(n_estimators=100,max_depth=5,min_samples_leaf=5,
             class_weight="balanced",random_state=47,n_jobs=1).fit(effector_features(x),y)
        self.footright=LogisticRegression(C=.25,class_weight="balanced",max_iter=500,random_state=47).fit(foot_features(x[f]),y[f]==2)
    def score(self,x):
        s=self.direction.predict_proba(spatial_direction(x))[:,1]
        v=self.effector.predict_proba(effector_features(x))
        p=np.zeros((len(x),5))
        p[:,self.effector.classes_]=v
        fr=self.footright.predict_proba(foot_features(x))[:,1]
        return dict(ind_side=s,foot=p[:,3],hand=p[:,1]+p[:,2],eff_left=p[:,1],eff_right=p[:,2],right_vs_foot=fr)

def personal_models(rows):
    out={}
    for p in sorted({r["person"] for r in rows}):
        try:out[p]=Heads([r for r in rows if r["person"]==p])
        except ValueError:out[p]=None
    return out

def enrich(old_scores,rows,shared,personal):
    """Alignment by person/run, no label/phase/identity fed into classifiers."""
    index={(r["person"],r["run"]):r for r in rows}
    out=[]
    for a in old_scores:
        r=index[a["person"],a["run"]];ok=r["ok"]
        if len(ok)!=len(a["ok"]) or not np.array_equal(a["tick"],r["tick"]):raise ValueError("Score alignment")
        v={k:np.full(len(ok),np.nan) for k in ("ind_side","foot","hand","eff_left","eff_right","right_vs_foot")}
        if ok.any():
            z=shared.score(r["x"][ok]);local=personal.get(r["person"])
            if local is not None:
                w=local.score(r["x"][ok]);z={k:.6*z[k]+.4*w[k] for k in z}
            for k in v:v[k][ok]=z[k]
        out.append(dict(a,**v,ind_local=personal.get(r["person"]) is not None,date=r["date"]))
    return out

def conflict(r):
    a=r["direction"];b=r["ind_side"]
    mismatch=((a>=CONFLICT)&(b<=1-CONFLICT))|((a<=1-CONFLICT)&(b>=CONFLICT))
    dual=(r["left"]>=CONFLICT)&(r["right"]>=CONFLICT)
    return mismatch|dual

def guard(r,proposal,config):
    """Veto only. No command can be created, relabeled, or re-timed."""
    proposal=np.asarray(proposal)
    if config is None:return np.zeros_like(proposal)
    side,margin,pair=config
    if side<.5 or margin<0 or pair<.5:raise ValueError("Invalid guard configuration")
    keys=("direction","left","right","ind_side","foot","hand","eff_left","eff_right","right_vs_foot")
    ok=r["ok"].copy()
    for k in keys:ok&=np.isfinite(r[k])
    ok&=~conflict(r)&(r["hand"]>=HAND_MIN)&(r["hand"]-r["foot"]>=margin)
    left=(proposal==1)&(r["ind_side"]<=1-side)&(r["eff_left"]>=r["foot"])
    right=(proposal==2)&(r["ind_side"]>=side)&(r["eff_right"]>=r["foot"])&(r["right_vs_foot"]>=pair)
    return np.where(ok&(left|right),proposal,0)

def old_commands(scores,f):
    b=f["baseline"];t=f["delayed"]
    base=[old.baseline(r,b["mt"],b["dt"]) for r in scores]
    prop=[old.protected(r,c,t["vt"],t["rt"],t["st"]) for r,c in zip(scores,base)]
    return base,prop

def person_metrics(rows,cmd):
    result={}
    for p in sorted({r["person"] for r in rows}):
        ix=[i for i,r in enumerate(rows) if r["person"]==p]
        result[p]=old.RiskAudit([rows[i] for i in ix]).metric([cmd[i] for i in ix])
    return result

def acceptable(rows,base,new):
    """Observed constraints per domain AND person, including class-specific risks."""
    a=old.RiskAudit(rows);b=a.metric(base);z=a.metric(new)
    if not old.passes(z) or not old.compare(b,z)["no_increase"]:return False
    pp=person_metrics(rows,base);pn=person_metrics(rows,new)
    return all(old.passes(pn[k]) and old.compare(pp[k],pn[k])["no_increase"] for k in pn)

def calibrate(rows,base,proposal):
    """No target evaluation labels; none means safe abstention."""
    if not rows:return None,dict(correct=0)
    a=old.RiskAudit(rows);best=None
    for c in GRID:
        z=[guard(r,p,c) for r,p in zip(rows,proposal)]
        k=old.rank(a.metric(z))
        if k[0]<=0 or not acceptable(rows,base,z):continue
        metric=k+tuple(c)
        if best is None or metric>best[0]:best=metric,c
    if best is None:return None,old.totals(a.metric([np.zeros_like(p) for p in proposal]))
    c=best[1]
    return c,old.totals(a.metric([guard(r,p,c) for r,p in zip(rows,proposal)]))

def calibrate_people(rows,base,proposal):
    pars={};details={}
    for p in sorted({r["person"] for r in rows}):
        ix=[i for i,r in enumerate(rows) if r["person"]==p]
        a=[rows[i] for i in ix];b=[base[i] for i in ix];z=[proposal[i] for i in ix]
        pars[p],details[p]=calibrate(a,b,z)
    return pars,details

def drift_vector(r):
    """Unlabeled run-level robust location in sensorimotor spectral features.
    No target labels, cue phase, trial ID, or direction enters this statistic.
    """
    ok=r["ok"]&np.isfinite(r["x"]).all((1,2))
    if ok.sum()<40 or ok.mean()<.80:return None
    return np.median(r["x"][ok][:,SPATIAL+MIDLINE,2:],axis=0).reshape(-1)

def drift_distance(a,b):
    if a is None or b is None:return None
    delta=np.abs(a-b)
    return float(max(np.median(delta),np.quantile(delta,.9)/2))

def drift_references(rows):
    out={}
    for p in sorted({r["person"] for r in rows}):
        z=[drift_vector(r) for r in rows if r["person"]==p]
        z=[x for x in z if x is not None]
        if not z:out[p]=(None,None);continue
        a=np.stack(z);ref=np.median(a,0)
        # Fixed before evaluation; a conservative floor for sparse calibration.
        distances=[drift_distance(a[i],np.median(np.delete(a,i,0),0)) for i in range(len(a))] if len(a)>1 else []
        out[p]=(ref,max(1.,max(distances,default=0.)+.25))
    return out

def drift_gate(rows,cmd,reference):
    """Prequential run-level gate: first run observes only, following runs
    can use only the previous chronological run. Missing/poor reference blocks.
    """
    out=[];info=[];history={}
    for r,p in zip(rows,cmd):
        key=(r["person"],r["date"])
        ref,limit=reference.get(r["person"],(None,None))
        before=history.get(key)
        allowed=bool(before is not None and before[0]+1==r["run"] and
            before[1] is not None and limit is not None and before[1]<=limit)
        out.append(p.copy() if allowed else np.zeros_like(p))
        # Compute AFTER deciding current commands; current run never gates itself.
        value=drift_distance(drift_vector(r),ref)
        info.append(dict(person=r["person"],date=r["date"],run=r["run"],previous_distance=None if before is None else before[1],
            observed_distance=value,limit=limit,allowed=allowed,commands_suppressed=int((p>0).sum()) if not allowed else 0))
        history[key]=(r["run"],value)
    return out,info
