"""v2.3 adaptive class budget allocation and causal temporal evidence.

Offline research only. Shared empirical budgets on finite calibration/audit
records do not establish real-world safety or statistical guarantees.
"""
from itertools import product
import numpy as np
from .tiered_risk import CLASSES,LIMITS,TIERS,_groups,_hit,_candidate_grid,_stricter,measure_class
from .risk_fusion import _validate,pack_records,SELECTION_MARGIN

UNITS=16
HISTORY=(1,2,3)
METHODS=("matched_v22","adaptive_only","temporal_only","adaptive_temporal","adaptive_temporal_half")

def temporal_view(p,history):
    """Quality-weighted trailing averages of completed windows only.
    Require contiguous, same non-gross stratum history. No future samples,
    no bridge over invalid windows, record boundary, or stratum transition.
    Unsupported history cannot emit. Current votes support pooled winner
    only when the winners agree; current activity votes are unchanged.
    """
    if history not in HISTORY:raise ValueError("Invalid evidence history.")
    if history==1:return p
    ok=p["ok"];ix=np.flatnonzero(ok);n=len(ok)
    s=np.full(n,-2,int);s[ok]=p["strata"]
    w=np.zeros(n);w[ok]=1-.75*p["severity"]
    a=np.zeros(n);a[ok]=p["a"]
    q=np.zeros((n,4));q[ok]=p["q"]
    complete=s>=0;ws=w.copy();av=a*w;qv=q*w[:,None]
    for lag in range(1,history):
        same=np.zeros(n,bool);same[lag:]=(s[lag:]==s[:-lag])&(s[lag:]>=0)
        complete&=same
        ws[lag:]+=w[:-lag];av[lag:]+=a[:-lag]*w[:-lag];qv[lag:]+=q[:-lag]*w[:-lag,None]
    keep=complete[ix];aa=np.zeros(len(ix));qq=np.full((len(ix),4),.25)
    aa[keep]=av[ix[keep]]/ws[ix[keep]];qq[keep]=qv[ix[keep]]/ws[ix[keep],None]
    votes=np.where(keep&(qq.argmax(1)==p["q"].argmax(1)),p["votes"],0)
    top=np.sort(qq,axis=1)
    return {**p,"a":aa,"q":qq,"votes":votes,"active":np.where(keep,p["active"],0),"margin":top[:,-1]-top[:,-2]}

def allocations(total):
    """Discrete predeclared shares: positive allocations summing to total.
    Full = 16 units, half = 8; at least one eighth of the chosen total/class.
    """
    if total not in (8,16):raise ValueError("Invalid joint budget.")
    step=total//8
    return [x for x in product(range(step,6*step,step),repeat=4) if sum(x)==total]

def within(r,units,margin=1.):
    if not 0<units<=10:raise ValueError("Invalid class allocation.")
    return all(r[k]<=v*units/UNITS*margin+1e-12 for k,v in LIMITS.items())

def _max_windows(hits,cells):
    return np.maximum.reduce([hits[:,ix].mean(1) for ix in cells])

def _max_trials(hits,cells):
    out=np.zeros(len(hits))
    for ix,inv,n in cells:
        order=np.argsort(inv,kind="stable");ii=inv[order]
        starts=np.r_[0,np.flatnonzero(ii[1:]!=ii[:-1])+1]
        if len(starts)!=n:raise ValueError("Trial accounting.")
        out=np.maximum(out,np.maximum.reduceat(hits[:,ix[order]],starts,axis=1).mean(1))
    return out

def _menu(p,g,c,fusion,history):
    """Enumerate the same gate grid as v2.2, score each mask once for all
    allowed budget allocations. Vectorized group and distinct-trial risks.
    """
    policies=list(_candidate_grid(g["shift"]))
    hits=np.stack([_hit(p,c,x) for x in policies])
    risks=dict(idle=_max_windows(hits,g["idle"]),rest=_max_windows(hits,g["rest"]),
        wrong=_max_windows(hits,[ix for k in CLASSES if k!=c for ix in g["neg"][k]]))
    # Pre-filter candidates that cannot fit even the largest share.
    keep=np.ones(len(hits),bool)
    for k,v in risks.items():keep&=v<=LIMITS[k]*10/UNITS*SELECTION_MARGIN+1e-12
    ii=np.flatnonzero(keep);hh=hits[ii]
    if not len(ii):return {}
    vals={k:v[ii] for k,v in risks.items()}
    vals["idle_trial"]=_max_trials(hh,g["idle_trial"])
    vals["wrong_trial"]=_max_trials(hh,[v for k in CLASSES if k!=c for v in g["cell_trials"][k]])
    rec=np.stack([hh[:,ix].mean(1) for ix in g["cells"][c]],axis=1)
    # Same lexicographic gate objective as v2.2 for instantaneous uniform.
    out={}
    for units in (1,2,3,4,5,6,8,10):
        good=np.ones(len(ii),bool)
        for k,v in vals.items():good&=v<=LIMITS[k]*units/UNITS*SELECTION_MARGIN+1e-12
        idx=np.flatnonzero(good)
        if not len(idx):continue
        def key(j):
            pol=policies[ii[j]]
            return (float(rec[j].min()),float(rec[j].mean()),-vals["wrong"][j],-vals["idle"][j],-vals["wrong_trial"][j],-vals["rest"][j],-pol["dwell"],-pol["votes"],-pol["margin"],-pol["slope"])
        j=max(idx,key=key);pol=policies[ii[j]];r={k:float(v[j]) for k,v in vals.items()};r["recall"]=rec[j].tolist()
        out[units]=(key(j),{**pol,"fusion":fusion,"history":history,"units":units,"selection":r})
    return out

def select_policies(candidates):
    """All menus and allocations frozen on gate selection data only.
    Compare uniform instantaneous, adaptive instantaneous, uniform temporal,
    adaptive temporal, and half-joint-budget adaptive temporal.
    """
    if not candidates:raise ValueError("No fusion candidates.")
    packed={k:pack_records(v) for k,v in candidates.items()};groups={k:_groups(p) for k,p in packed.items()}
    views={(k,h):temporal_view(p,h) for k,p in packed.items() for h in HISTORY}
    menus={c:{h:{} for h in HISTORY} for c in CLASSES}
    for c in CLASSES:
        for k in packed:
            for h in HISTORY:
                for u,item in _menu(views[k,h],groups[k],c,k,h).items():
                    old=menus[c][h].get(u)
                    if old is None or item[0]>old[0]:menus[c][h][u]=item
    def best(c,u,hs):
        options=[menus[c][h][u] for h in hs if u in menus[c][h]]
        if options:return max(options,key=lambda x:x[0])[1]
        return dict(enabled=False,activity=1.,confidence=1.,slope=0.,votes=3,margin=1.,dwell=3,shift_enabled=False,
                    fusion=next(iter(packed)),history=1,units=u,selection={**dict.fromkeys(LIMITS,0.),"recall":[0.]*3})
    result={}
    for method,total,hs,adaptive in (("matched_v22",16,(1,),False),("adaptive_only",16,(1,),True),("temporal_only",16,HISTORY,False),
                                    ("adaptive_temporal",16,HISTORY,True),("adaptive_temporal_half",8,HISTORY,True)):
        alloc=allocations(total) if adaptive else [(total//4,)*4]
        def rank(pols):
            r=np.asarray([p["selection"]["recall"] for p in pols]).mean(0)
            return (float(r.min()),float(r.mean()),-sum(p["selection"]["wrong"] for p in pols),-sum(p["selection"]["idle"] for p in pols))
        chosen=max(([best(c,u,hs) for c,u in zip(CLASSES,a)] for a in alloc),key=rank)
        result[method]={}
        for c,primary in zip(CLASSES,chosen):
            k=primary["fusion"];p=views[k,primary["history"]];g=groups[k];out=[]
            for i,t in enumerate(TIERS):
                q=_stricter(primary,i);r=measure_class(_hit(p,c,q),p,g,c)
                if not within(r,q["units"],SELECTION_MARGIN):raise ValueError("Gate allocation exceeded.")
                out.append({**q,"tier":t,"selection":r})
            result[method][str(c)]=out
    return result

def audit_policies(policies,records):
    """One independent audit, first passing precommitted tier or off.
    No reallocation using audit or evaluation outcomes. No threshold search.
    """
    packed={k:pack_records(v) for k,v in records.items()};groups={k:_groups(p) for k,p in packed.items()}
    views={(k,h):temporal_view(p,h) for k,p in packed.items() for h in HISTORY}
    result={}
    for key,family in policies.items():
        total=8 if key.endswith("_half") else 16
        if sum(family[str(c)][0]["units"] for c in CLASSES)!=total:raise ValueError("Joint allocation mismatch.")
        result[key]={}
        for c in CLASSES:
            checked=[]
            for q in family[str(c)]:
                k=q["fusion"];g=groups[k];p=views[k,q["history"]]
                r=measure_class(_hit(p,c,q),p,g,c)
                good=bool(q["enabled"] and (not q["shift_enabled"] or g["shift"]) and within(r,q["units"]))
                checked.append({**q,"audit":r,"audit_pass":good})
            pick=next((i for i,x in enumerate(checked) if x["audit_pass"]),None)
            result[key][str(c)]=dict(tiers=checked,selected=pick)
    return result

def decisions(records,policies):
    """Compute temporal views once on identical timelines. Conflicting
    positive classes abstain; no runner-up or unaudited output.
    """
    packed={}
    for k,r in records.items():
        a,q,s,v,av,mv,m,ok=_validate(*(r[x] for x in ("a","q","strata","severity","active","votes","margin","ok")))
        packed[k]=dict(a=a,q=q,strata=s,severity=v,active=av,votes=mv,margin=m,ok=ok)
    ref=next(iter(packed.values()))
    if any(not np.array_equal(p["ok"],ref["ok"]) or not np.array_equal(p["strata"],ref["strata"]) or not np.array_equal(p["severity"],ref["severity"]) for p in packed.values()):raise ValueError("Fusion chronology mismatch.")
    views={(k,h):temporal_view(p,h) for k,p in packed.items() for h in HISTORY}
    out={}
    for key,policy in policies.items():
        hit=np.zeros((4,len(ref["ok"])),bool)
        for c in CLASSES:
            row=policy[str(c)];i=row["selected"]
            if i is None:continue
            q=row["tiers"][i]
            if not q.get("audit_pass",False):continue
            hit[c-1]=_hit(views[q["fusion"],q["history"]],c,q)
        count=hit.sum(0);one=count==1;d=np.full(len(count),-1,int);d[one]=hit[:,one].argmax(0)+1
        out[key]=(d,int((count>1).sum()))
    return out
