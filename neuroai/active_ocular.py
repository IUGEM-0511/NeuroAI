"""Group-level active calibration, task-matched references and stable protection.

Retrospective acquisition simulation on eligible historical recordings, not
prospective eye-event acquisition or causal clean-EEG recovery.
"""
import numpy as np
from . import counterfactual as cf, ocular_correction as oc, spatial_ocular as so
from . import identifiable_ocular as io, typed_ocular as typed

BUDGETS=(4,8,16,32)
BANDS=((8,13),(13,30))
def take(r,q):return {k:v[q] for k,v in r.items()}
def reliable_groups(r,kind):
    valid=oc.valid(r["x"],r["e"])
    q=valid & ((r["opt"]>0) if kind==4 else (r["opt"]==kind))
    return cf.group_first(q,r["group"])

def active_order(e,fs):
    """Diverse bounded EOG morphology; no motor labels or held observations.

    Leverage in regularized information matrix favors coverage of unresolved
    dimensions; robust standardization prevents high-amplitude outlier chasing.
    """
    if not len(e):return np.empty(0,int)
    f=typed.features(e,fs)
    if not np.isfinite(f).all():raise ValueError("invalid EOG features")
    mid=np.median(f,axis=0);mad=np.median(abs(f-mid),axis=0)
    x=np.clip((f-mid)/np.maximum(1.4826*mad,.05),-3,3)
    # Unit norm + intercept, preventing amplitude alone from setting priority.
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1)
    x=np.c_[np.ones(len(x)),x]
    inv=np.eye(x.shape[1]);left=np.ones(len(x),bool);order=[]
    for _ in range(len(x)):
        score=np.einsum("ij,jk,ik->i",x,inv,x);score[~left]=-np.inf
        k=int(np.argmax(score));order.append(k);left[k]=False
        u=inv@x[k];inv-=np.outer(u,u)/(1+x[k]@u)
    return np.array(order)
def select(r,kind,n,fs,mode):
    ids=reliable_groups(r,kind)
    if mode=="active":ids=ids[active_order(r["e"][ids],fs)]
    elif mode!="chronological":raise ValueError("mode")
    # Complete selected groups, only valid same-type rows; equal group budget.
    # One representative per group for actual regression prevents long groups
    # dominating; quiet group budget is independent and common to both arms.
    return ids[:n]
def transfer_fit(r,ids,fs):
    if not len(ids):return None
    e=oc.predictor(r["e"][ids],fs).transpose(0,2,1);x=oc.predictor(r["x"][ids],fs).transpose(0,2,1)
    z=e.reshape(-1,e.shape[-1]);y=x.reshape(-1,x.shape[-1]);s=np.maximum(np.sqrt(np.mean(z*z,0)),.01);u=z/s
    return np.linalg.solve(u.T@u/len(u)+.15*np.eye(u.shape[1]),u.T@y/len(u))/s[:,None]
def transfer_evidence(r,kind,coef,fs):
    p,q=reliable_groups(r,kind),reliable_groups(r,0)
    if coef is None or not len(p) or not len(q):return None
    def stat(ids):
        x=oc.predictor(r["x"][ids],fs);e=oc.predictor(r["e"][ids],fs);d=np.einsum("net,ec->nct",e,coef)
        norm=np.maximum(np.sum(x*x,(1,2)),1e-12)
        return np.sum(x*x-(x-d)**2,(1,2))/norm,np.sum(d*d,(1,2))/norm
    gain,_=stat(p);_,cost=stat(q)
    return dict(positive=len(p),quiet=len(q),gain=float(np.median(gain)),positive_fraction=float(np.mean(gain>0)),quiet_cost=float(np.median(cost)))
def pass_evidence(m):
    return bool(m and min(m["positive"],m["quiet"])>=8 and m["gain"]>=.02 and m["positive_fraction"]>=.75 and m["quiet_cost"]<=.10)
class Acquisition:
    def __init__(self,fs):self.fs=fs;self.meta={};self.selected={};self.coefs={}
    def fit(self,f,t,c,kinds=(4,)):
        self.meta={};self.selected={};self.coefs={}
        for k in kinds:
            available=len(reliable_groups(f,k));target=8;results={};chosen={}
            for mode in ("chronological","active"):
                table=[];coefs={}
                for n in BUDGETS:
                    if available<n:continue
                    ids=select(f,k,n,self.fs,mode);coef=transfer_fit(f,ids,self.fs)
                    v=transfer_evidence(t,k,coef,self.fs);coefs[n]=coef
                    table.append(dict(budget=n,tune=v))
                # Choose using tune, never choose on independent check.
                passed=[a["budget"] for a in table if a["budget"]>=target and pass_evidence(a["tune"])]
                b=min(passed) if passed else None
                check=transfer_evidence(c,k,coefs[b],self.fs) if b else None
                chosen[mode]=b
                results[mode]=dict(ladder=table,chosen=b,confirmation=check,ready=pass_evidence(check))
            # matched actual expert budget: active tune-selected budget, or
            # chronological selection, else first feasible budget >=8.
            budget=chosen["active"] or chosen["chronological"] or next((n for n in BUDGETS if target<=n<=available),None)
            shared={}
            if budget:
                for mode in results:
                    ids=select(f,k,budget,self.fs,mode);coef=transfer_fit(f,ids,self.fs)
                    self.selected[k,mode]=ids;self.coefs[k,mode]=coef
                    # Gate actual expert solely on historical fit/tune/check;
                    # no promotion merely due to diagnostic matched comparison.
                    v=transfer_evidence(t,k,coef,self.fs);w=transfer_evidence(c,k,coef,self.fs)
                    shared[mode]=dict(groups=budget,tune=v,confirmation=w,ready=pass_evidence(v) and pass_evidence(w))
            self.meta[k]=dict(available=available,deficit_to_minimum=max(0,target-available),
                tune_available=len(reliable_groups(t,k)),check_available=len(reliable_groups(c,k)),matched_budget=budget,
                methods=results,matched=shared)
        return self
    def requests(self):
        """Actionable historical group deficits; no promise of sufficiency.

        Select under-represented types first. If counts are sufficient but
        confirmation fails, request separate reliable controls rather than
        merely increasing the same training pool.
        """
        out={}
        for k,m in self.meta.items():
            need={name:max(0,8-m[key]) for name,key in (("fit","available"),("tune","tune_available"),("confirmation","check_available"))}
            ready=bool(m["matched"] and any(v["ready"] for v in m["matched"].values()))
            reason="collect missing type groups" if any(need.values()) else ("independent transfer passed" if ready else "verify quiet controls and transfer reproducibility")
            out[k]=dict(missing_groups=need,reason=reason,confirmed=ready)
        return out
    def audit(self,r):
        return {f"{k}:{m}":transfer_evidence(r,k,c,self.fs) for (k,m),c in self.coefs.items()}

def task_pairs(r,cutoff,fs,optical=False,max_distance=20):
    """Match within participant/date/class/phase, different trials, no reuse.

    Labels are evaluation/training-only. For optical data require independent
    positive eye event vs clean tracking; EOG-only high/low are weaker proxies.
    """
    q=oc.valid(r["x"],r["e"])&np.isin(r["y"],[1,2]);load=cf.load(r["e"],fs)
    low=q&(load<=cutoff);high=q&(load>cutoff)
    if optical:
        low&=r["opt"]==0;high&=r["opt"]>0
    runs=r.get("run",np.zeros(len(q),int))
    # Greedy fixed ordering by observed trial proximity; no EEG or outputs.
    candidates=[]
    for a in np.flatnonzero(high):
        for b in np.flatnonzero(low&(r["y"]==r["y"][a])&(r["phase"]==r["phase"][a])&(runs==runs[a])&(r["trial"]!=r["trial"][a])):
            dist=abs(int(r["trial"][a])-int(r["trial"][b]))
            if dist<=max_distance:candidates.append((dist,int(a),int(b)))
    used=set();trials=set();pairs=[]
    for _,a,b in sorted(candidates):
        # Whole trial used only once in entire matched evaluation; no
        # repeated adjacent windows masquerading as independent pairs.
        ta,tb=int(r["trial"][a]),int(r["trial"][b])
        if a in used or b in used or ta in trials or tb in trials:continue
        used.update((a,b));trials.update((ta,tb));pairs.append((a,b))
    return np.array(pairs,int).reshape(-1,2)
def pair_metrics(features,pairs):
    if not len(pairs):return dict(pairs=0,median=None,improved=0)
    a,b=pairs.T;raw=features["raw"]
    # Same reference raw low-load feature; use only finite complete pairs.
    q=np.isfinite(raw[a]).all(1)&np.isfinite(raw[b]).all(1)
    a,b=a[q],b[q]
    if not len(a):return dict(pairs=0,median=None,improved=0)
    ref=raw[b];base=np.linalg.norm(raw[a]-ref,axis=1)
    return dict(pairs=len(a),median=float(np.median(base)),arms={k:dict(median=float(np.median(np.linalg.norm(v[a]-ref,axis=1))),
       improved=int((np.linalg.norm(v[a]-ref,axis=1)<base-1e-8).sum())) for k,v in features.items()})

def band_axes(r,fs,cutoff,optical):
    q=oc.valid(r["x"],r["e"])&(cf.load(r["e"],fs)<=cutoff)
    if optical:q&=r["opt"]==0
    base=(r["y"]==0)&~np.isin(r.get("kind",np.full(len(q),"")),["feet","tongue"])
    out={};counts={}
    for band in BANDS:
        cov=cf.covariance(r["x"][q],fs,band);ids=np.flatnonzero(q);d={}
        for y in (0,1,2):
            use=base if y==0 else r["y"]==y
            a=np.flatnonzero(use[ids]);g=r["trial"][ids[a]]
            d[y]=np.stack([cov[a[g==k]].mean(0) for k in np.unique(g)]) if len(a) else np.empty((0,r["x"].shape[1],r["x"].shape[1]))
        counts[str(band)]={k:len(a) for k,a in d.items()}
        for k in (1,2):
            if min(len(d[k]),len(d[0]))<6:continue
            w,v=np.linalg.eigh(d[k].mean(0)-d[0].mean(0));out[band,k]=v[:,np.argmax(abs(w))]
    return out,counts
class StableProtection(cf.MotorProtection):
    def fit_dates(self,a,b,optical=False):
        self.fit(a,optical);old={k:v.copy() for k,v in self.axes.items()}
        first,ca=band_axes(a,self.fs,self.cutoff,optical);second,cb=band_axes(b,self.fs,self.cutoff,optical)
        self.axes={};self.old_axes=old;self.reference_axes=first;stats={}
        for band in BANDS:
            kept=[]
            for k in (1,2):
                u,v=first.get((band,k)),second.get((band,k));key=f"{band}:{k}"
                align=float(abs(u@v)) if u is not None and v is not None else None
                stats[key]=align
                if align is not None and align>=.6:
                    w=u+np.sign(u@v)*v;kept.append(w/np.linalg.norm(w))
            if kept:
                u,s,_=np.linalg.svd(np.stack(kept,1),full_matrices=False);self.axes[band]=u[:,s>.1]
        self.meta.update(first_counts=ca,second_counts=cb,agreement=stats,old_rank=sum(v.shape[1] for v in old.values()),
            consensus_rank=sum(v.shape[1] for v in self.axes.values()),ready=bool(self.axes))
        return self
    def drift(self,h,optical):
        held,_=band_axes(h,self.fs,self.cutoff,optical);out={}
        for band in BANDS:
            for k in (1,2):
                v=held.get((band,k))
                if v is None:continue
                def align(u):return float(np.linalg.norm(u.T@v)) if u is not None else None
                out[f"{band}:{k}"]=dict(old=align(self.old_axes.get(band)),consensus=align(self.axes.get(band)))
        return out

class VerticalMap:
    """Independent vertical-only spatial map, never force a type from EEG.

    Fit known labels on negative-task history. Cross-type controls and map
    agreement in independent history; no neural-causality assertion.
    """
    def __init__(self,fs):self.fs=fs;self.coef=None;self.meta={}
    def fit(self,f,t,c):
        ids=reliable_groups(f,3);self.coef=transfer_fit(f,ids,self.fs);meta=dict(groups=[len(reliable_groups(r,3)) for r in (f,t,c)],ready=False)
        # Compute signed spatial pattern separately from one or multiple
        # physical ocular inputs. Stable projection evidence; single HEO
        # cannot independently establish vertical physical source.
        if self.coef is None:self.meta=meta;return self
        def sim(r,k):
            s=transfer_fit(r,reliable_groups(r,k),self.fs)
            if s is None:return None
            a=self.coef.ravel();b=s.ravel()
            return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))
        a,b=sim(t,3),sim(c,3);other_t=[sim(t,k) for k in (1,2)];other_c=[sim(c,k) for k in (1,2)]
        ev_t=transfer_evidence(t,3,self.coef,self.fs);ev_c=transfer_evidence(c,3,self.coef,self.fs)
        distinct=bool(a is not None and b is not None and all(v is not None for v in other_t+other_c)
            and a-max(other_t)>=.10 and b-max(other_c)>=.10)
        meta.update(tune_similarity=a,check_similarity=b,tune_other=other_t,check_other=other_c,
            tune_evidence=ev_t,check_evidence=ev_c,physical_channels=f["e"].shape[1],distinct=distinct,
            ready=bool(min(meta["groups"])>=8 and a is not None and b is not None and min(a,b)>=.6 and distinct
                       and pass_evidence(ev_t) and pass_evidence(ev_c) and f["e"].shape[1]>=2))
        self.meta=meta;return self
    def audit(self,r):
        if self.coef is None:return None
        return {str(k):transfer_evidence(r,k,self.coef,self.fs) for k in (1,2,3)}
