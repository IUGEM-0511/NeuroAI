"""v6.4 offline diagnostics: assess experimental support, not causal EEG recovery."""
import itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import active_ocular as ac, ocular_correction as oc, counterfactual as cf
from . import spatial_ocular as so, typed_ocular_benchmark as old

TYPES={1:"blink",2:"horizontal",3:"vertical"}
CONDITIONS={1:"isolated blinks at randomized times; matched open-eye fixation",
            2:"left/right eye movements in both signs; independently vary amplitude",
            3:"up/down eye movements in both signs; independently vary amplitude"}

def _similar(a,b):
    if a is None or b is None:return None
    return float(np.vdot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))

def _rank(r,ids,fs):
    if not len(ids):return dict(rank=0,condition=None)
    e=oc.predictor(r["e"][ids],fs).transpose(0,2,1).reshape(-1,r["e"].shape[1])
    scale=np.sqrt(np.mean(e**2,0));e=e/np.maximum(scale,.01)
    s=np.linalg.svd(e,compute_uv=False)
    rank=int((s>max(s[0]*.05,1e-9)).sum())
    return dict(rank=rank,condition=float(s[0]/s[-1]) if rank==len(s) else None)

def diagnostics(f,t,c,fs,typed,physical_axes,optical,randomized=False):
    """No promotion from observed association. physical_axes is source metadata,
    never inferred from scalp EEG; randomized refers to verified factorial design."""
    out={}
    for k in (1,2,3,4):
        if k==4 and typed:continue
        if k!=4 and not typed:
            out[TYPES[k]]=dict(status="unidentified",reasons=["type labels unavailable"],
                requested=[CONDITIONS[k],"independent optical event labels and calibrated H/V EOG"])
            continue
        ids=[ac.reliable_groups(r,k) for r in (f,t,c)]
        counts=[len(i) for i in ids];quiet=[len(ac.reliable_groups(r,0)) for r in (f,t,c)]
        maps=[ac.transfer_fit(r,i,fs) for r,i in zip((f,t,c),ids)]
        rank=[_rank(r,i,fs) for r,i in zip((f,t,c),ids)]
        ev=[ac.transfer_evidence(r,k,maps[0],fs) for r in (t,c)]
        sim=[_similar(maps[0],a) for a in maps[1:]]
        other=[]
        if k!=4:
            for r in (t,c):
                other.append([_similar(maps[0],ac.transfer_fit(r,ac.reliable_groups(r,j),fs)) for j in TYPES if j!=k])
        distinct=bool(other and all(a is not None for a in sim) and all(all(b is not None for b in a) for a in other)
                      and all(a-max(b)>=.10 for a,b in zip(sim,other)))
        reasons=[];requests=[]
        if min(counts+quiet)<8:reasons.append("group/control deficit");requests.append("disjoint fit/tune/check sessions with at least 8 positive and quiet groups each (diagnostic floor)")
        if physical_axes<2 or any(a["rank"]<2 for a in rank):
            reasons.append("independent physical axes absent or rank deficient");requests.append("independent horizontal and vertical EOG with signed, separately excited axes")
        if not optical:reasons.append("no independent optical labels");requests.append("synchronized optical event labels, amplitude and anchors")
        if any(a is None or a<.6 for a in sim):reasons.append("transfer map unstable");requests.append("repeat type-specific isolated ocular excitation on another date")
        if not all(ac.pass_evidence(a) for a in ev):reasons.append("transfer/quiet-control failure");requests.append("balanced quiet controls and independent transfer confirmation")
        if k!=4 and not distinct:reasons.append("type specificity unproven");requests.append(CONDITIONS[k]+" and cross-type matched controls")
        if not randomized:reasons.append("no independently randomized ocular x motor conditions");requests.append("factorial rest/left/right × fixation/blink/horizontal/vertical with matched prompts")
        out[TYPES.get(k,"mixed")]=dict(status="unidentified" if reasons else "design_supported_not_causal_proof",
            reasons=reasons,requested=requests,groups=counts,quiet=quiet,rank=rank,similarities=sim,
            other_similarity=other,distinct=distinct,transfer=ev,deficits=[max(0,8-n) for n in counts])
    return out

def local_features(r,names,fs):
    # Raw EEG spatial contrast, independent algorithm, NOT independent sensor.
    a=np.einsum("kc,nct->nkt",so.laplacian(names),r["x"])
    z=oc.power(a,fs,False).astype(float)
    p=np.log(np.maximum(z,1e-12))
    b=np.stack([p[:,1:4].mean(1),p[:,4:12].mean(1)],1)
    return np.c_[b.reshape(len(b),4),(b[:,:,0]-b[:,:,1]),b.mean(2)]

def effect(f,r,load_cut,optical):
    q=np.isfinite(f).all(1)&oc.valid(r["x"],r["e"])&(cf.load(r["e"],r["x"].shape[-1])<=load_cut)
    if optical:q&=r["opt"]==0
    groups=[]
    for y in (0,1,2):
        ids=np.flatnonzero(q&(r["y"]==y))
        if len(ids)==0:return None
        # Negative tasks included, no class-specific outcome-dependent filters.
        g=r["trial"][ids]
        rows=np.stack([f[ids[g==v]].mean(0) for v in np.unique(g)])
        if len(rows)<6:return None
        groups.append(rows)
    scale=np.maximum(np.concatenate(groups).std(0),.05)
    base=groups[0].mean(0)
    return np.stack([(groups[1].mean(0)+groups[2].mean(0))/2-base,
                    groups[1].mean(0)-groups[2].mean(0)])/scale

class Witness:
    """Separate motion and hand models using only concordant raw local effects."""
    def __init__(self,names,fs,optical):
        self.names=tuple(names);self.fs=fs;self.optical=optical;self.models={};self.meta={}
    def fit(self,a,b,cut):
        fa,fb=[local_features(r,self.names,self.fs) for r in (a,b)]
        ea,eb=[effect(f,r,cut,self.optical) for f,r in ((fa,a),(fb,b))]
        self.meta={"effects":[v.tolist() if v is not None else None for v in (ea,eb)],"stable":{}}
        if ea is None or eb is None:return self
        f=np.concatenate((fa,fb));y=np.r_[a["y"],b["y"]]
        q=np.isfinite(f).all(1)&(y>=0)
        for j,k in enumerate(("motion","direction")):
            stable=np.flatnonzero((ea[j]*eb[j]>0)&(np.minimum(abs(ea[j]),abs(eb[j]))>=.05))
            self.meta["stable"][k]=stable.tolist()
            use=q if j==0 else q&(y>0)
            label=(y[use]>0).astype(int) if j==0 else (y[use]==2).astype(int)
            if not len(stable) or len(np.unique(label))!=2:continue
            z=f[use][:,stable];sc=StandardScaler().fit(z)
            cl=LogisticRegression(C=.1,class_weight="balanced",max_iter=500,random_state=0).fit(sc.transform(z),label)
            self.models[k]=(stable,sc,cl)
        return self
    def predict(self,f):
        z=np.full((len(f),3),np.nan)
        if len(self.models)!=2:return z
        q=np.isfinite(f).all(1)
        if not q.any():return z
        def score(k):
            i,s,c=self.models[k];return c.predict_proba(s.transform(f[q][:,i]))[:,1]
        m,d=score("motion"),score("direction")
        z[q]=np.c_[m,1-d,d]
        return z

def guard(raw,candidate,witness,threshold=.65,eligible=None):
    """Only raw abstentions, no direction flips; unsupported witness abstains."""
    if not .5<threshold<=1:raise ValueError("threshold")
    a,b=old.commands(raw),old.commands(candidate)
    i=np.arange(len(a))
    use=(a==0)&(b>0)&np.isfinite(witness).all(1)&(witness[:,0]>=threshold)&(witness[i,b]>=threshold)
    if eligible is not None:use&=eligible
    z=raw.copy();z[use]=candidate[use]
    return z

def pair_decisions(fraw,fcorr,pairs,y,raw,corr):
    a,b=np.asarray(pairs,int).reshape(-1,2).T
    q=np.isfinite(fraw[a]).all(1)&np.isfinite(fraw[b]).all(1)&np.isfinite(fcorr[a]).all(1)
    a,b=a[q],b[q]
    d0=np.linalg.norm(fraw[a]-fraw[b],axis=1);d1=np.linalg.norm(fcorr[a]-fraw[b],axis=1)
    p,q=old.commands(raw)[a],old.commands(corr)[a];target=y[a]
    closer=d1<d0-1e-8
    return dict(pairs=len(a),closer=int(closer.sum()),
        closer_recovered=int((closer&(p!=target)&(q==target)).sum()),
        closer_lost=int((closer&(p==target)&(q!=target)).sum()),
        closer_still_incorrect=int((closer&(p!=target)&(q!=target)).sum()),
        closer_still_correct=int((closer&(p==target)&(q==target)).sum()),
        farther_recovered=int((~closer&(p!=target)&(q==target)).sum()))

def attribute(f0,f1,s0,s1,y,valid,head,scale,names):
    """Exact linear decision log-odds attribution, not neural source localization."""
    a,b=old.commands(s0),old.commands(s1);q=valid&(b>0)&(b!=a)&(b!=y)
    idx=np.flatnonzero(q);target=b[idx];ref=np.where(y[idx]>0,y[idx],0)
    d=(f1[idx]-f0[idx])/scale.scale_
    terms=d*(head.coef_[target]-head.coef_[ref])
    # Probability clipping can destroy log-odds for saturated predictions.
    # Verify checkpoint probabilities, then use exact model logits.
    def ratio(f,s):
        if not len(idx):return np.empty(0)
        x=scale.transform(f[idx]);logit=head.decision_function(x)
        if not np.allclose(head.predict_proba(x),s[idx],rtol=1e-5,atol=1e-6):
            raise ValueError("checkpoint score mismatch")
        i=np.arange(len(idx))
        return logit[i,target]-logit[i,ref]
    expected=ratio(f1,s1)-ratio(f0,s0)
    reconstructed=terms.sum(1)
    err=float(np.max(abs(reconstructed-expected),initial=0.))
    if err>1e-3:raise ValueError(f"Feature/log-odds mismatch: {err}")
    n=sum(k in names for k in so.MOTOR)
    z=terms.reshape(len(idx),2,12,n)
    def summary(mask):
        t=z[mask]
        return dict(n=len(t),sum=float(t.sum()),absolute=float(t[:,0].sum()),relative=float(t[:,1].sum()),
            bands={f"{6+2*i}-{8+2*i}":float(t[:,:,i,:].sum()) for i in range(12)},
            electrodes={k:float(t[:,:,:,i].sum()) for i,k in enumerate(k for k in so.MOTOR if k in names)})
    return dict(false=summary(y[idx]==0),wrong_direction=summary(y[idx]>0),max_log_odds_error=err,
        events=[dict(index=int(i),target=int(k),reference=int(j),delta=float(d)) for i,k,j,d in zip(idx,target,ref,reconstructed)])

def schedule(seed=640,repeats=12,dates=4):
    """Protocol proposal only; balanced randomized independent 3x4 cells, not data."""
    if repeats<1 or dates<4:raise ValueError("schedule")
    rng=np.random.default_rng(seed);cells=list(itertools.product(("rest","left","right"),("fixation","blink","horizontal","vertical")))
    rows=[]
    for date in range(dates):
        signs={cell:rng.permutation(np.tile([-1,1],(repeats+1)//2)[:repeats]) for cell in cells if cell[1] in ("horizontal","vertical")}
        for block in range(repeats):
            for order,i in enumerate(rng.permutation(len(cells))):
                task,eye=cells[i]
                rows.append(dict(date=date+1,block=block+1,order=order+1,task=task,ocular=eye,
                    ocular_sign=int(signs[task,eye][block]) if eye in ("horizontal","vertical") else 0,
                    delay_s=float(rng.uniform(.8,2.2)),partition=("fit" if date<dates-3 else "tune" if date==dates-3 else "check" if date==dates-2 else "held")))
    return rows
