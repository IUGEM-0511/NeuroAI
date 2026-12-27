"""v6.8 offline baseline reliability and chronological personal selection.

Scores concern recorded task assignments; not causal intent or hardware safety.
A reference is a measured earlier segment, never assumed to be clean rest.
Historical checkpoints contain reference means, not pair differences. The latter
are audited separately on new data, not used to tune the common policy.
"""
import numpy as np
from scipy.special import expit
from . import cognitive_evidence as ce, rhythm_alignment as ra

MODES=("abs","rolling","event","hybrid")
BUDGET=10
MIN_GROUPS=8
MIN_GAIN=.03
MIN_COVERAGE=.75
MAX_DISTANCE=3.
MIN_EFFECT=.10

def group_means(r,x):
    """A whole record/trial/condition counts once, never a window pseudo-trial."""
    x=np.asarray(x);out=[];y=[]
    for rec in np.unique(r["record"]):
        a=r["record"]==rec
        for tr in np.unique(r["trial"][a]):
            for target in (False,True):
                q=a&(r["trial"]==tr)&((r["y"]>0)==target)
                v=x[q];v=v[np.isfinite(v).reshape(len(v),-1).all(1)] if len(v) else v
                if len(v):out.append(v.mean(0));y.append(int(target))
    return np.asarray(y,int),np.asarray(out)

def paired_auc(r,b,c):
    q=np.isfinite(b)&np.isfinite(c)
    y,s=group_means(ce.subset(r,q),np.c_[b[q],c[q]])
    n=[int((y==k).sum()) for k in (0,1)]
    if not len(s) or min(n)<MIN_GROUPS:return dict(groups=n,common=int(q.sum()),baseline=None,auc=None,gain=None)
    a,z=ra.auc(y,s[:,0]),ra.auc(y,s[:,1])
    return dict(groups=n,common=int(q.sum()),baseline=a,auc=z,gain=z-a)

def log_bands(x):
    # v6.7 2-Hz bins, first 12*n features are log power, 6..30 Hz.
    n=x.shape[1]//24
    if x.ndim!=2 or n not in (2,3) or x.shape[1]!=24*n:raise ValueError("central montage shape")
    z=x[:,:12*n].reshape(-1,12,n)
    return np.c_[z[:,1:3].mean((1,2)),z[:,4:11].mean((1,2))]

def reference(r,mode,key):
    if mode not in ("event","rolling"):raise ValueError("reference mode")
    # Exactly inverts x - mean(reference); current features cancel.
    return log_bands(r["abs_"+key]-r[mode+"_"+key])

def central(r,key="motor"):
    return log_bands(r["abs_"+key])

def fit_reference(cal,key):
    y,x=group_means(cal,central(cal,key))
    if not len(x) or (y==0).sum()<MIN_GROUPS:return None
    x=x[y==0];med=np.median(x,0);mad=np.maximum(.30,1.4826*np.median(np.abs(x-med),0))
    return med,mad

def reliability(r,profile,key):
    """Relative-reference plausibility against earlier nonmotor groups.
    This proxy is not a probability or a guarantee of uncontaminated baseline."""
    n=len(r["y"]);out={}
    for mode in ("rolling","event"):
        v=reference(r,mode,key);d=np.full(n,np.inf)
        if profile is not None:
            med,mad=profile;q=np.isfinite(v).all(1);d[q]=np.max(np.abs(v[q]-med)/mad,axis=1)
        out[mode]=(d<=MAX_DISTANCE)
    if profile is None:out["hybrid"]=np.zeros(n,bool)
    else:
        ev=reference(r,"event",key);ro=reference(r,"rolling",key)
        agreement=np.max(np.abs(ev-ro)/profile[1],axis=1)<=MAX_DISTANCE
        out["hybrid"]=out["event"]&out["rolling"]&agreement
    out["abs"]=np.ones(n,bool)
    return out

def effects(r,mode,key):
    # Use the actual two-band relative or absolute change as a class contrast,
    # with no presumed sign. The hybrid uses event-relative physiological check.
    actual="event" if mode=="hybrid" else mode
    y,x=group_means(r,log_bands(r[actual+"_"+key]))
    if not len(x) or min((y==0).sum(),(y==1).sum())<MIN_GROUPS:return np.full(2,np.nan)
    return (np.median(x[y==1],0)-np.median(x[y==0],0))/np.maximum(.30,1.4826*np.median(np.abs(x-np.median(x,0)),0))

def stability(e,v):
    return np.isfinite(e)&np.isfinite(v)&(np.sign(e)==np.sign(v))&(np.abs(e)>=MIN_EFFECT)&(np.abs(v)>=MIN_EFFECT)

def chronological(a,b):
    if len(a["y"])==0 or len(b["y"])==0:raise ValueError("empty chronological split")
    if len(set(a["record"])&set(b["record"])):raise ValueError("whole-record split required")
    if set(a["person"])!=set(b["person"]) or len(set(a["person"]))!=1 or set(a["domain"])!=set(b["domain"]):raise ValueError("identity")
    if a["session"].max()>=b["session"].min():raise ValueError("not earlier")

def relevant_key(r,cal):
    # Choose from earlier physical support only, not held outcomes.
    return "motor" if np.isfinite(cal["abs_motor"]).all(1).mean()>=.75 else "pair"

def get_stage(st,r,cal,mode,budget,key):
    a,_=st.heads[(mode,key)].predict(r,cal,budget)
    # No silent evidence substitution for mode selection. Base comparator
    # includes v6.7's independent measured-montage fallback.
    return a

def source_stage(st,r,key):
    a=get_stage(st,r,None,"abs",0,key)
    if key in ra.FALLBACK:
        b=get_stage(st,r,None,"abs",0,ra.FALLBACK[key]);a=np.where(np.isfinite(a),a,b)
    return a

def arms(st,r,early,key,ref):
    base=source_stage(st,r,"motor")
    valid=reliability(r,ref,key);result={"source":base};raw={};quality={}
    for mode in MODES:
        z=get_stage(st,r,early,mode,BUDGET,key)
        q=valid[mode]&np.isfinite(z);quality[mode]=q;raw[mode]=z
        result[mode]=np.where(q,z,base)
    return result,quality,raw

def personal_policy(st,early,validation):
    chronological(early,validation);key=relevant_key(validation,early)
    ref=fit_reference(early,key)
    scores,quality,raw=arms(st,validation,early,key,ref)
    audit={};candidates=[]
    # Compare chosen predictions on the *same full available support*.
    # Relative modes must also beat personal absolute on common raw support.
    for mode in MODES:
        val=paired_auc(validation,scores["source"],scores[mode])
        eff_a,eff_b=effects(early,mode,key),effects(validation,mode,key)
        coherent=stability(eff_a,eff_b)
        cover=float(quality[mode].mean())
        matched=paired_auc(validation,raw["abs"],np.where(quality[mode],raw[mode],np.nan))
        allowed=val["gain"] is not None and val["gain"]>=MIN_GAIN and cover>=MIN_COVERAGE
        if mode!="abs":
            allowed=allowed and coherent.any() and matched["gain"] is not None and matched["gain"]>=MIN_GAIN
        audit[mode]=dict(validation=val,vs_personal_abs=matched,coverage=cover,
            early_effect=[float(x) if np.isfinite(x) else None for x in eff_a],validation_effect=[float(x) if np.isfinite(x) else None for x in eff_b],
            stable=coherent.tolist(),eligible=bool(allowed))
        if allowed:candidates.append((val["gain"],-MODES.index(mode),mode))
    choice=max(candidates)[2] if candidates else "source"
    return choice,key,ref,audit

def cognitive(st,r,early,budget=BUDGET):
    """Negative-only alignment shifts logits by a constant for each head.
    One-sided clamp can only reduce motor support, not improve within-head AUC.
    It remains a diagnostic, not a guarantee of target recall."""
    key="cognitive" if np.isfinite(early["abs_cognitive"]).all(1).mean()>=.75 else "lite"
    h=st.heads[("abs",key)]
    source,_=h.predict(r,None,0);personal,a=h.predict(r,early,budget);p,_=h.profile(early,budget)
    shift=0. if p is None else float(-p[0]@p[1])
    clamp=np.minimum(source,personal)
    return source,personal,clamp,dict(key=key,logit_shift=shift,profile=a)

def predict(st,early,validation,r):
    chronological(early,validation);chronological(validation,r)
    choice,key,ref,audit=personal_policy(st,early,validation)
    scores,quality,raw=arms(st,r,early,key,ref)
    source,adapt,clamp,cog=cognitive(st,r,early)
    out=dict(motor_source=scores["source"],motor_selected=scores[choice],**{"motor_"+m:scores[m] for m in MODES},
        **{"valid_"+m:quality[m] for m in MODES},
        direction=source_stage(st,r,"direction"),cognitive_source=source_stage(st,r,"cognitive"),
        cog_source=source,cog_personal=adapt,cog_clamped=clamp)
    # Direct reference pair disagreement: audit only for fresh extraction.
    diagnostics={}
    for m in ("event","rolling"):
        k="refdiff_"+m+"_"+key
        if k in r:
            v=log_bands(r[k]);q=np.isfinite(v).all(1)
            good=q&quality[m];bad=q&~quality[m]
            diagnostics[m]=dict(n=int(q.sum()),median_mu_beta=np.median(v[q],0).tolist() if q.any() else None,
                accepted=int(good.sum()),rejected=int(bad.sum()),
                accepted_median=np.median(v[good],0).tolist() if good.any() else None,
                rejected_median=np.median(v[bad],0).tolist() if bad.any() else None)
    return out,dict(choice=choice,key=key,validation=audit,cognitive=cog,reference_pair_audit=diagnostics)

def cognitive_metrics(r,s):
    y=r["y"];base=s["cog_source"];p=s["cog_personal"];c=s["cog_clamped"]
    q=np.isfinite(base)&np.isfinite(p)&np.isfinite(c)
    def counts(mask):
        a=mask&q
        return dict(n=int(a.sum()),source=int((a&(base>=.5)).sum()),personal=int((a&(p>=.5)).sum()),clamped=int((a&(c>=.5)).sum()))
    return dict(negative={str(k):counts((y==0)&(r["kind"]==k)) for k in np.unique(r["kind"][y==0])},hand=counts(y>0))
