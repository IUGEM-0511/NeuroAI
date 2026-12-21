"""v2.1 empirical risk-constrained expert selection and independent audit.

Causal research classifications only; never hardware commands. Finite,
correlated calibration/audit windows do NOT establish a safety guarantee.
"""
import numpy as np
from .dual_stage import checked_motor,confirm_candidates,MIN_GROUP
from .robust_activity import ACTIVITY_GRID,CONF_GRID

IDLE_LIMIT=.05
TIGHT_LIMIT=.025
REST_LIMIT=.005
SELECTION_MARGIN=.8
SLOPES=(0.,.1)
VOTES=(0,2)
MARGINS=(0.,.10)


def expert_evidence(a,q,fused_motor):
    """Count active experts and motor experts choosing the fused class;
    top-two fused class margin. No true labels or physiological inference."""
    a=np.asarray(a,dtype=float);q=np.asarray(q,dtype=float)
    f=checked_motor(fused_motor)
    if a.shape!=(len(f),3) or q.shape!=(len(f),3,4) or not np.isfinite(a).all() or not np.isfinite(q).all() or ((a<0)|(a>1)).any() or (q<0).any() or not np.allclose(q.sum(2),1,atol=1e-5):
        raise ValueError("Invalid expert scores.")
    active=(a>=.5).sum(1)
    votes=(q.argmax(2)==f.argmax(1)[:,None]).sum(1)
    top=np.sort(f,axis=1)
    return active,votes,top[:,-1]-top[:,-2]


def _validate(a,q,strata,severity,active,votes,margin,valid):
    q=checked_motor(q);a=np.asarray(a,dtype=float);s=np.asarray(strata);r=np.asarray(severity)
    av=np.asarray(active);mv=np.asarray(votes);m=np.asarray(margin);ok=np.asarray(valid)
    if any(x.shape!=(len(q),) for x in (a,s,r,av,mv,m)) or ok.ndim!=1 or ok.dtype!=bool or ok.sum()!=len(q):
        raise ValueError("Invalid chronology.")
    if not all(np.isfinite(x).all() for x in (a,r,m)) or ((a<0)|(a>1)|(r<0)|(r>1)|(m<0)|(m>1)).any() or not np.isin(s,(-1,0,1)).all() or not np.isin(av,(0,1,2,3)).all() or not np.isin(mv,(0,1,2,3)).all():
        raise ValueError("Invalid evidence.")
    return a,q,s,r,av,mv,m,ok


def _pred(a,winner,conf,strata,severity,av,mv,margin,ok,policy,*,veto=False):
    c=np.full(len(a),-1,int)
    if policy["enabled"]:
        allow=(strata==0)|((strata==1)&policy["shift_enabled"])
        at=np.minimum(policy["activity"]+policy["slope"]*severity,.999)
        c[allow&(a<=1-at)]=0
        use=allow&(a>=at)&(conf>=policy["class_conf"])&(av>=policy["votes"])&(mv>=policy["votes"])&(margin>=policy["margin"])
        if not veto:c[use]=winner[use]
    full=np.full(len(ok),-1,int);full[ok]=c
    return confirm_candidates(full,policy["dwell"])


def risk_decisions(a,q,strata,severity,active,votes,margin,valid,policy):
    """Unknown/gross shift/rejected candidates cannot produce active output.
    A failed audit vetoes active output (retains already-valid idle decisions).
    No post-audit threshold retuning. Policy search uses research labels only.
    """
    a,q,s,r,av,mv,m,ok=_validate(a,q,strata,severity,active,votes,margin,valid)
    if not .5<=policy["activity"]<=1 or not .25<=policy["class_conf"]<=1 or not 0<=policy["slope"]<=.25 or policy["votes"] not in (0,2,3) or not 0<=policy["margin"]<=1 or policy["dwell"] not in (1,2,3):
        raise ValueError("Invalid risk policy.")
    return _pred(a,q.argmax(1)+1,q.max(1),s,r,av,mv,m,ok,policy,veto=not policy.get("audit_pass",False))


def pack_records(records):
    """Concatenate recordings separated by an invalid sentinel. No dwell state
    bridges sessions, perturbation copies, or gaps."""
    arrays={k:[] for k in ("a","q","strata","severity","active","votes","margin","ok","truth","group","record","trial")}
    trial_offset=0
    for i,r in enumerate(records):
        a,q,s,v,av,mv,m,ok=_validate(r["a"],r["q"],r["strata"],r["severity"],r["active"],r["votes"],r["margin"],r["ok"])
        y=np.asarray(r["truth"]);t=np.asarray(r["trial"])
        g=int(r["group"])
        if y.shape!=ok.shape or t.shape!=ok.shape or g not in (0,1,2,3,4) or not np.isin(y,(-1,0,1,2,3,4)).all() or (g>=3 and not (y==-1).all()) or (g<3 and (t[y>=0]<0).any()):
            raise ValueError("Invalid independent risk record.")
        # unique trial key per record; perturbation variants remain distinct risk groups
        t=np.where(t>=0,t+trial_offset,-1);trial_offset=max(trial_offset,int(t.max())+1)
        for k,x in zip(("a","q","strata","severity","active","votes","margin"),(a,q,s,v,av,mv,m)):arrays[k].append(x)
        arrays["ok"].append(np.r_[ok,False]);arrays["truth"].append(np.r_[y,-1]);arrays["trial"].append(np.r_[t,-1])
        arrays["group"].append(np.r_[np.full(len(ok),g),-1]);arrays["record"].append(np.r_[np.full(len(ok),i),-1])
    out={k:np.concatenate(v) for k,v in arrays.items()}
    return out


def risk_groups(p):
    ok=p["ok"];y=p["truth"];g=p["group"]
    strata=np.full(len(ok),-2,int);strata[ok]=p["strata"]
    idle=[np.flatnonzero(ok&(g==k)&(y==0)) for k in range(3)]
    active=[np.flatnonzero(ok&(g==k)&(y>0)) for k in range(3)]
    rest=[np.flatnonzero(ok&(g==k)) for k in (3,4)]
    if any(len(x)==0 for x in idle+active+rest):raise ValueError("Missing task/rest risk group.")
    shifted=all(sum(int((strata[ix]==1).sum()) for ix in group)>=MIN_GROUP for group in (idle,active,rest))
    ib=idle+[ix[strata[ix]==s] for ix in idle for s in (0,1) if (strata[ix]==s).sum()>=MIN_GROUP]
    rb=rest+[ix[strata[ix]==s] for ix in rest for s in (0,1) if (strata[ix]==s).sum()>=MIN_GROUP]
    # Recording-level checks avoid pooling away a bad rest recording.
    rb.extend(np.flatnonzero(ok&(p["record"]==i)) for i in np.unique(p["record"][ok&(g>=3)]))
    trials=[]
    for ix in idle:
        # Trial with any incorrectly accepted activity; denominators are distinct
        # labeled idle trials, not assumed independent time windows.
        _,inv=np.unique(p["trial"][ix],return_inverse=True)
        trials.append((ix,inv,int(inv.max())+1))
    return dict(idle=ib,rest=rb,active=active,trials=trials,shift_supported=shifted)


def measure(pred,p,groups):
    idle=max(float((pred[ix]>0).mean()) for ix in groups["idle"])
    rest=max(float((pred[ix]>0).mean()) for ix in groups["rest"])
    trial=max(float(np.count_nonzero(np.bincount(inv,weights=pred[ix]>0,minlength=n))/n) for ix,inv,n in groups["trials"])
    recall=[float((pred[ix]==p["truth"][ix]).mean()) for ix in groups["active"]]
    return dict(worst_idle=idle,worst_rest=rest,worst_idle_trial=trial,correct_active=recall)


def _check_budget(r,limit,mult=1.):
    return r["worst_idle"]<=limit*mult+1e-12 and r["worst_rest"]<=REST_LIMIT*mult+1e-12 and r["worst_idle_trial"]<=2*limit*mult+1e-12


def _search_pack(p,groups,base,conf,slope,votes,margin,dwell):
    pol=dict(enabled=True,activity=base,class_conf=conf,slope=slope,votes=votes,margin=margin,dwell=dwell,shift_enabled=groups["shift_supported"])
    d=_pred(p["a"],p["winner"],p["confidence"],p["strata"],p["severity"],p["active"],p["votes"],p["margin"],p["ok"],pol)
    return pol,measure(d,p,groups)


def choose_risk_policy(candidates,*,limits=(IDLE_LIMIT,TIGHT_LIMIT),conflict=True):
    """Select fusion type + gate against independent policy-selection records.

    Worst observed task idle window and trial risks, rest eye/subgroup and
    recording risks. Select at 80% of prespecified audit budgets; maximize
    worst-condition correct active fraction, then mean, then lower risk.
    Returns a disabled policy when no candidate is feasible. This is an
    empirical criterion, not a confidence bound or risk guarantee.
    """
    if not candidates or not limits or any(not 0<v<=IDLE_LIMIT for v in limits):raise ValueError("Invalid risk search.")
    best={limit:None for limit in limits}
    for fusion,records in candidates.items():
        p=pack_records(records);groups=risk_groups(p)
        p.update(winner=p["q"].argmax(1)+1,confidence=p["q"].max(1))
        grid_votes=VOTES if conflict else (0,)
        grid_margin=MARGINS if conflict else (0.,)
        for a in ACTIVITY_GRID:
            for c in CONF_GRID:
                for slope in SLOPES:
                    for votes in grid_votes:
                        for margin in grid_margin:
                            for dw in (1,2):
                                pol,r=_search_pack(p,groups,a,c,slope,votes,margin,dw)
                                rec=r["correct_active"];key=(min(rec),np.mean(rec),-r["worst_idle"],-r["worst_rest"],-r["worst_idle_trial"],-dw,-votes,-margin,-slope)
                                for limit in limits:
                                    if _check_budget(r,limit,SELECTION_MARGIN) and (best[limit] is None or key>best[limit][0]):
                                        best[limit]=(key,{**pol,"fusion":fusion,"idle_limit":limit,"selection":r,"audit_pass":False})
    out={}
    for limit,b in best.items():
        out[limit]=b[1] if b is not None else dict(enabled=False,activity=1.,class_conf=1.,slope=0.,votes=0,margin=0.,dwell=1,shift_enabled=False,fusion=next(iter(candidates)),idle_limit=limit,selection=dict(worst_idle=0.,worst_rest=0.,worst_idle_trial=0.,correct_active=[0.,0.,0.]),audit_pass=False)
    return out


def audit_policy(policy,records):
    """One-shot veto on independent held-out records. Do not search/tune here.
    Shift support must be sufficient again when shifted output is enabled.
    The returned copy preserves every learned parameter.
    """
    p=pack_records(records);g=risk_groups(p)
    d=_pred(p["a"],p["q"].argmax(1)+1,p["q"].max(1),p["strata"],p["severity"],p["active"],p["votes"],p["margin"],p["ok"],policy)
    r=measure(d,p,g)
    passed=bool(policy["enabled"] and _check_budget(r,policy["idle_limit"]) and (not policy["shift_enabled"] or g["shift_supported"]))
    return {**policy,"audit":r,"audit_shift_supported":g["shift_supported"],"audit_pass":passed}
