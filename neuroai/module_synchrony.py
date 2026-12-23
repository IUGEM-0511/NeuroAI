"""Causal module evidence synchronization and independent historical calibration.
Offline research, no live actuator policy. Labels are used only in historical
fitting and retrospective audit, never in temporal prediction.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from . import effector_rhythm as rhythm, topology_benchmark as topo
from . import delayed_intent as old, delayed_intent_data as dd

HEADS=tuple(h[0] for h in rhythm.HEADS)
IDENTITY=(1.,0.)
MODULES=(("motion",(0,1,2,3),(1,2)),("direction",(1,2),(2,)))
MIN_DELTA=.003
MIN_PER_CLASS=2

def history_partition(r,stage):
    """Whole source trial+adjacent blank group; no overlapping trial windows.
    Zhou IDs are 3*k+1 (task) and 3*k+2 (adjacent blank). All groups have
    the same partition on a given recording; gaps in ticks remain gaps.
    """
    if r["domain"]!="zhou" or stage not in (0,1,2):raise ValueError("History partition")
    return rhythm.subset(r,(r["trial"]//3)%3==stage)

def trial_scores(rows,head,classes,target):
    """One mean per labeled trial; classes 4/5/6 treated as nonhand."""
    items=[]
    for r in rows:
        y=np.where(np.isin(r["y"],(1,2,3)),r["y"],0)
        q=r["ok"]&np.isfinite(r[head])&np.isin(y,classes)
        for c,t in sorted(set(zip(y[q],r["trial"][q]))):
            i=q&(y==c)&(r["trial"]==t)
            items.append((r["person"],r["date"],int(c in target),float(r[head][i].mean())))
    return items

def strata(items):
    out={}
    for p,j,y,s in items:out.setdefault((p,j),[[],[]])[y].append(s)
    return out

def balanced_loss(pair):
    n,p=pair
    if min(len(n),len(p))<MIN_PER_CLASS:return None
    return float((np.mean(np.asarray(n)**2)+np.mean((1-np.asarray(p))**2))/2)

def select_heads(broad,adaptive):
    """Per-head retention only if independent evidence improves Brier on
    *every* eligible historical date, with at least two distinct dates.
    Missing or insufficient strata default to broad, never adaptive.
    """
    keep={};detail={}
    for name,classes,target in rhythm.HEADS:
        a=strata(trial_scores(broad,name,classes,target));b=strata(trial_scores(adaptive,name,classes,target))
        delta={}
        for key,pair in a.items():
            if key not in b:continue
            aa,bb=balanced_loss(pair),balanced_loss(b[key])
            # Score exactly same eligible trials (same availability assumed;
            # fail closed when class counts differ).
            if aa is not None and bb is not None and [len(x) for x in pair]==[len(x) for x in b[key]]:delta[key]=aa-bb
        adequate=len({j for _,j in delta})>=2 and set(delta)==set(a)==set(b)
        keep[name]=bool(adequate and all(v>=MIN_DELTA for v in delta.values()))
        detail[name]={f"{p}/day{j}":float(x) for (p,j),x in delta.items()}
    return keep,detail

def gate(broad,adaptive,keep):
    if any((broad[k]!=adaptive[k]) for k in ("person","date","run")) or not np.array_equal(broad["tick"],adaptive["tick"]):raise ValueError("Score alignment")
    return dict(broad,**{h:adaptive[h] if keep.get(h,False) else broad[h] for h in HEADS})

def params(items,prior=IDENTITY,min_dates=2):
    """Date/person and class balanced regularized monotone Platt map.
    Each trial counts once; prior retained if coverage is inadequate.
    Not an estimate of the real-world probability of intended movement.
    """
    q=strata(items);usable={k:v for k,v in q.items() if balanced_loss(v) is not None}
    if len({j for _,j in usable})<min_dates:return tuple(prior),False
    x=[];Y=[];w=[]
    for v in usable.values():
        for c,a in enumerate(v):
            x.extend(a);Y.extend([c]*len(a));w.extend([.5/len(a)/len(usable)]*len(a))
    x=logit(np.clip(x,1e-5,1-1e-5));Y=np.asarray(Y);w=np.asarray(w)
    prior=np.asarray(prior,float)
    def loss(z):
        p=z[0]*x+z[1]
        return float(np.sum(w*(np.logaddexp(0,p)-Y*p))+.04*np.sum((z-prior)**2))
    fit=minimize(loss,prior,bounds=((.20,2.50),(-1.50,1.50)),method="L-BFGS-B")
    if not fit.success or not np.isfinite(fit.x).all():return tuple(prior),False
    return tuple(float(a) for a in fit.x),True

def calibrate(rows,prior=None,min_dates=2):
    prior=prior or {h:IDENTITY for h,_,_ in MODULES}
    z={};f={}
    # Derived output modules calibrated independently; no direction labels from
    # foot/rest and no target date labels enter any map.
    for h,c,t in MODULES:z[h],f[h]=params(trial_scores(rows,h,c,t),prior[h],min_dates)
    return z,f

def apply(r,maps):
    out=dict(r)
    for h,_,_ in MODULES:
        p=np.asarray(r[h],float);z=np.full(len(p),np.nan);q=np.isfinite(p)
        a,b=maps[h];z[q]=expit(a*logit(np.clip(p[q],1e-5,1-1e-5))+b)
        out[h]=z
    return out

def lag(a,k):
    if k==0:return a.copy()
    z=np.zeros(len(a),dtype=a.dtype)
    if k<len(a):z[k:]=a[:-k]
    return z

def synchronize(r,mt,dt,horizon):
    """Both modules must provide two consecutive confirmations.
    A bounded past-only lag permits one module to lead by <= horizon hops.
    Current evidence floors, directional agreement and contiguous good
    samples throughout the lag are mandatory. Never bridge a bad/gap tick.
    No trial labels or phases read. h=0 exactly synchronous persistence.
    """
    if horizon not in (0,1,2) or not .5<=dt<=1.01 or not 0<=mt<=1.01:raise ValueError("Invalid synchrony config")
    mo=np.asarray(r["motion"]);di=np.asarray(r["direction"]);tick=np.asarray(r["tick"])
    good=np.asarray(r["ok"],bool)&np.isfinite(mo)&np.isfinite(di)
    cont=np.r_[False,np.diff(tick)==1]
    consecutive=good&lag(good,1)&cont
    mc=consecutive&(mo>=mt)&lag(mo>=mt,1)
    result=np.zeros(len(mo),int)
    # At most 0.5 seconds additional evidence age at 250 ms hops.
    for side in (1,2):
        conf=di if side==2 else 1-di
        dc=consecutive&(conf>=dt)&lag(conf>=dt,1)
        cmd=mc&dc
        walk=good&(mo>=max(.40,mt-.15))&(conf>=max(.55,dt-.15))
        valid=walk.copy()
        for k in range(1,horizon+1):
            valid&=lag(cont,k-1)&lag(walk,k)
            # Current other module must still confirm, and no stale evidence
            # may pass a weak/opposed direction or sub-floor motion window.
            cmd|=valid&((mc&lag(dc,k))|(dc&lag(mc,k)))
        result[cmd]=side
    return result

def commands(rows,config):
    return [np.zeros(len(r["ok"]),int) for r in rows] if config is None else [synchronize(r,*config) for r in rows]

def derive(broad,adaptive,keep,maps=None):
    out=[topo.decision(gate(a,b,keep)) for a,b in zip(broad,adaptive,strict=True)]
    return [apply(r,maps) for r in out] if maps is not None else out
