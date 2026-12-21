"""v2.2 per-output-class empirical risk budgets and precommitted fallback.

Offline research classifications only. Risk budgets on finite correlated
calibration records are not deployment guarantees. No physical commands.
"""
from itertools import product
import numpy as np
from .risk_fusion import pack_records, risk_groups, _validate, IDLE_LIMIT, REST_LIMIT, SELECTION_MARGIN
from .robust_activity import ACTIVITY_GRID, CONF_GRID
from .dual_stage import MIN_GROUP

CLASSES=(1,2,3,4)
# Four class-specific output risk allowances sum to the joint limits.
LIMITS=dict(idle=IDLE_LIMIT,idle_trial=2*IDLE_LIMIT,rest=REST_LIMIT,wrong=.08,wrong_trial=.16)
TIERS=("primary","guarded","conservative")

def _groups(p):
    g=risk_groups(p);y=p["truth"];ok=p["ok"];group=p["group"]
    strata=np.full(len(ok),-2,int);strata[ok]=p["strata"]
    cells={c:[np.flatnonzero(ok&(group==k)&(y==c)) for k in range(3)] for c in CLASSES}
    if any(len(x)<MIN_GROUP for a in cells.values() for x in a):raise ValueError("Missing class calibration support.")
    shift=bool(g["shift_supported"] and all(sum((strata[ix]==1).sum() for ix in a)>=MIN_GROUP for a in cells.values()))
    neg={c:a+[ix[strata[ix]==s] for ix in a for s in (0,1) if (strata[ix]==s).sum()>=MIN_GROUP] for c,a in cells.items()}
    def trials(ix):
        _,inv=np.unique(p["trial"][ix],return_inverse=True)
        return ix,inv,int(inv.max())+1
    return dict(idle=g["idle"],rest=g["rest"],idle_trial=g["trials"],cells=cells,neg=neg,
                cell_trials={c:[trials(ix) for ix in a] for c,a in cells.items()},shift=shift)

def _hit(p,klass,pol):
    """Only one emitted class; complete chronology, including gap resets."""
    if not pol.get("enabled",False):return np.zeros(len(p["ok"]),bool)
    at=np.minimum(pol["activity"]+pol["slope"]*p["severity"],.999999)
    allow=(p["strata"]==0)|((p["strata"]==1)&pol["shift_enabled"])
    hit=allow&(p["q"].argmax(1)+1==klass)&(p["a"]>=at)&(p["q"][:,klass-1]>=pol["confidence"])&(p["active"]>=pol["votes"])&(p["votes"]>=pol["votes"])&(p["margin"]>=pol["margin"])
    full=np.zeros(len(p["ok"]),bool);full[p["ok"]]=hit
    out=full.copy()
    for lag in range(1,pol["dwell"]):
        out[:lag]=False;out[lag:]&=full[:-lag]
    return out

def _trial_rate(hit,info):
    ix,inv,n=info
    return float(np.count_nonzero(np.bincount(inv,weights=hit[ix],minlength=n))/n)

def measure_class(hit,p,g,klass):
    """Worst risk for an emitted class, including each other true class."""
    wrong=[ix for c in CLASSES if c!=klass for ix in g["neg"][c]]
    trials=[v for c in CLASSES if c!=klass for v in g["cell_trials"][c]]
    return dict(idle=max(float(hit[ix].mean()) for ix in g["idle"]),
        rest=max(float(hit[ix].mean()) for ix in g["rest"]),
        idle_trial=max(_trial_rate(hit,v) for v in g["idle_trial"]),
        wrong=max(float(hit[ix].mean()) for ix in wrong),
        wrong_trial=max(_trial_rate(hit,v) for v in trials),
        recall=[float(hit[ix].mean()) for ix in g["cells"][klass]])

def _within(r,scale=1.,margin=1.):
    return all(r[k]<=v*scale*margin/len(CLASSES)+1e-12 for k,v in LIMITS.items())

def _candidate_grid(shift):
    for a,c,s,v,m,d in product(ACTIVITY_GRID,CONF_GRID,(0.,.1),(0,2),(0.,.10),(1,2)):
        yield dict(enabled=True,activity=a,confidence=c,slope=s,votes=v,margin=m,dwell=d,shift_enabled=shift)

def _best(p,g,klass,fusion):
    """Filter all candidate masks by window budgets, then trial budgets.
    Gate-only labels; no audit scores enter the search."""
    policies=list(_candidate_grid(g["shift"]))
    hits=np.stack([_hit(p,klass,x) for x in policies])
    keep=np.ones(len(hits),bool)
    for key,cells in (("idle",g["idle"]),("rest",g["rest"]),("wrong",[ix for c in CLASSES if c!=klass for ix in g["neg"][c]])):
        cap=LIMITS[key]*SELECTION_MARGIN/len(CLASSES)
        for ix in cells:
            keep &= hits[:,ix].mean(1)<=cap+1e-12
    best=None
    for i in np.flatnonzero(keep):
        r=measure_class(hits[i],p,g,klass)
        if not _within(r,margin=SELECTION_MARGIN):continue
        pol=policies[i];rec=r["recall"]
        key=(min(rec),np.mean(rec),-r["wrong"],-r["idle"],-r["wrong_trial"],-r["rest"],-pol["dwell"],-pol["votes"],-pol["margin"],-pol["slope"])
        if best is None or key>best[0]:best=(key,{**pol,"fusion":fusion,"selection":r})
    return best

def _stricter(primary,level):
    """Precommitted, nested masks; never changes fusion, winning class or shift."""
    p={k:v for k,v in primary.items() if k!="selection"}
    if level==1:p.update(activity=min(1.,p["activity"]+.04),confidence=min(1.,p["confidence"]+.04),dwell=max(2,p["dwell"]))
    if level==2:p.update(activity=min(1.,p["activity"]+.08),confidence=min(1.,p["confidence"]+.08),votes=max(2,p["votes"]),margin=min(1.,p["margin"]+.05),dwell=max(3,p["dwell"]))
    return p

def select_tiers(candidates):
    """Learn primary from gate only. Freeze two tighter variants before audit."""
    if not candidates:raise ValueError("No fusion candidates.")
    packed={k:pack_records(v) for k,v in candidates.items()};groups={k:_groups(p) for k,p in packed.items()}
    out={}
    for c in CLASSES:
        best=None
        for k,p in packed.items():
            item=_best(p,groups[k],c,k)
            if item is not None and (best is None or item[0]>best[0]):best=item
        if best is None:
            k=next(iter(packed));pol=dict(enabled=False,activity=1.,confidence=1.,slope=0.,votes=3,margin=1.,dwell=3,shift_enabled=False,fusion=k)
        else:pol=best[1]
        k=pol["fusion"];p=packed[k];g=groups[k]
        tiers=[]
        for i,name in enumerate(TIERS):
            q=_stricter(pol,i);r=measure_class(_hit(p,c,q),p,g,c)
            if not _within(r,margin=SELECTION_MARGIN):raise ValueError("Nested selection risk exceeded.")
            tiers.append({**q,"tier":name,"selection":r})
        out[str(c)]=tiers
    return out

def audit_tiers(tiers,records):
    """Independent one-shot audit of the precommitted family. Fixed priority:
    first passing tier, or off. No threshold search on audit. Each class gets
    one quarter of risk budgets, so the union cannot exceed their sum on the
    audited groups; removing conflicting labels only reduces those risks.
    """
    packed={k:pack_records(v) for k,v in records.items()};groups={k:_groups(p) for k,p in packed.items()}
    out={}
    for c in CLASSES:
        options=tiers[str(c)]
        if len(options)!=len(TIERS) or tuple(x["tier"] for x in options)!=TIERS:raise ValueError("Invalid tier family.")
        checked=[]
        for q in options:
            k=q["fusion"];p=packed[k];g=groups[k];hit=_hit(p,c,q);r=measure_class(hit,p,g,c)
            good=bool(q["enabled"] and (not q["shift_enabled"] or g["shift"]) and _within(r))
            checked.append({**q,"audit":r,"audit_pass":good})
        pick=next((i for i,x in enumerate(checked) if x["audit_pass"]),None)
        out[str(c)]=dict(tiers=checked,selected=pick)
    return out

def decisions(records,policy,*,primary_only=False):
    """Return positive classification or -1 abstention. No default idle claim.
    Suppress conflicts, never substitute a runner-up. Unapproved tier is off.
    All fusions must provide the identical complete chronology.
    """
    if not records:raise ValueError("No score records.")
    packed={}
    for k,r in records.items():
        a,q,s,v,av,mv,m,ok=_validate(*(r[x] for x in ("a","q","strata","severity","active","votes","margin","ok")))
        packed[k]=dict(a=a,q=q,strata=s,severity=v,active=av,votes=mv,margin=m,ok=ok)
    ref=next(iter(packed.values()))
    if any(not np.array_equal(p["ok"],ref["ok"]) or not np.array_equal(p["strata"],ref["strata"]) or not np.array_equal(p["severity"],ref["severity"]) for p in packed.values()):raise ValueError("Fusion chronology mismatch.")
    hit=np.zeros((4,len(ref["ok"])),bool)
    for c in CLASSES:
        row=policy[str(c)];i=0 if primary_only else row["selected"]
        if i is None:continue
        q=row["tiers"][i]
        if not q.get("audit_pass",False):continue
        hit[c-1]=_hit(packed[q["fusion"]],c,q)
    out=np.full(len(ref["ok"]),-1,int);one=hit.sum(0)==1
    out[one]=hit[:,one].argmax(0)+1
    return out,int((hit.sum(0)>1).sum())

def direction_metrics(y,d):
    """Exact distinction: wrong positive movement vs rejected/idle movement."""
    y=np.asarray(y);d=np.asarray(d)
    if y.shape!=d.shape or not np.isin(y,(0,1,2,3,4)).all() or not np.isin(d,(-1,0,1,2,3,4)).all():raise ValueError("Invalid decision array.")
    mat=np.zeros((5,6),int);np.add.at(mat,(y,d+1),1)
    by={}
    for c in CLASSES:
        n=int((y==c).sum());right=int(((y==c)&(d==c)).sum());wrong=int(((y==c)&(d>0)&(d!=c)).sum())
        by[str(c)]=dict(n=n,correct=right,wrong=wrong,miss_or_idle=n-right-wrong,recall=right/n if n else None,wrong_fraction=wrong/n if n else None)
    n=sum(v["n"] for v in by.values());w=sum(v["wrong"] for v in by.values());right=sum(v["correct"] for v in by.values())
    return dict(confusion=mat.tolist(),columns=[-1,0,1,2,3,4],by_class=by,active_n=n,correct=right,wrong=w,miss_or_idle=n-right-w,
                wrong_active_fraction=w/n if n else None,correct_active_fraction=right/n if n else None,
                wrong_positive_all_fraction=float(((d>0)&(d!=y)).mean()) if len(y) else None)
