"""v3.0 offline drift-aware routing, auditable failure decomposition.

A route uses only earlier unlabeled 60-second references and development-frozen
thresholds. Held day-two labels are used for diagnostics and policy evaluation,
not model fitting or adaptation. This module does not issue physical commands.
"""
from itertools import product
import numpy as np
from scipy.stats import spearmanr
from . import cross_day as cd

STRENGTHS=(.5,1.)
ROUTES=("all","low","high")
CANDIDATE_GRID=tuple(product(STRENGTHS,ROUTES,cd.GRID))
FIXED=(.70,.65,.35)
V29=(.50,.90,0.)

def drift(d1,d2):
    """Log-Euclidean distance per eigen-direction of normalized covariance.

    The reference is G^(-1/2), so log(G) = -2 log(reference).
    No scored segments, trial metadata or labels enter this function.
    """
    if not d1["ref_ok"] or not d2["ref_ok"]:return None
    x=-2*cd.spd(d1["ref"],np.log);y=-2*cd.spd(d2["ref"],np.log)
    bands=np.sqrt(np.sum((x-y)**2,axis=(1,2))/cd.N)
    rms1=float(d1["prefix_rms"]);rms2=float(d2["prefix_rms"])
    return dict(distance=float(np.sqrt(np.mean(bands**2))),bands=bands.tolist(),
                amplitude_log_ratio=float(np.log(rms2/rms1)) if min(rms1,rms2)>0 else None,
                prefix_valid_day1=int(d1["prefix_good"]),prefix_valid_day2=int(d2["prefix_good"]))

def interpolate(r1,r2,strength):
    if not 0<=strength<=1:raise ValueError("Invalid strength")
    if strength==0:return np.array(r1,copy=True)
    if strength==1:return np.array(r2,copy=True)
    return cd.spd((1-strength)*cd.spd(r1,np.log)+strength*cd.spd(r2,np.log),np.exp,False)

def threshold(records):
    vals=[r["drift"]["distance"] for r in records if r["drift"] is not None and r["adaptation_available"]]
    return float(np.median(vals)) if vals else None

def route(record,mode,cutoff):
    if mode not in ROUTES:raise ValueError("Invalid route")
    if record["drift"] is None or not record["adaptation_available"]:return False
    if mode=="all":return True
    if cutoff is None:return False
    low=record["drift"]["distance"]<=cutoff
    return bool(low if mode=="low" else not low)

def candidate(record,policy,cutoff):
    """Recovery/veto only; never overwrite accepted left or invalid segment."""
    base=record["base"]
    if policy is None:return base.copy()
    strength,mode,params=policy
    if not route(record,mode,cutoff):return base.copy()
    scores=record["adapted"][float(strength)]
    pred=cd.candidate(base,scores["heads"],scores["hard"],params)
    pred[~record["ok"]]=-1
    return pred

def paired(records,predictions):
    if len(records)!=len(predictions) or len({r["person"] for r in records})!=len(records):raise ValueError("One record per independent person required")
    out={str(k):dict(added=0,removed=0,people=0,people_new=0,people_net_increase=0) for k in (0,1,2)}
    for r,p in zip(records,predictions):
        if p.shape!=r["base"].shape:raise ValueError("Prediction shape mismatch")
        for k in (0,1,2):
            mask=r["y"]==k
            if not mask.any():continue
            added=int((mask&(p==2)&(r["base"]!=2)).sum())
            removed=int((mask&(p!=2)&(r["base"]==2)).sum())
            d=out[str(k)];d["added"]+=added;d["removed"]+=removed;d["people"]+=1;d["people_new"]+=int(added>0);d["people_net_increase"]+=int(added>removed)
    return out

def strict_gain(d):
    # Strict added trial identity protection, stronger than just net counts.
    return d["2"]["added"]>d["2"]["removed"] and all(d[str(k)]["people"]>0 and d[str(k)]["added"]==0 for k in (0,1))

def select(records):
    cut=threshold(records)
    seen=[]
    for strength,mode,params in CANDIDATE_GRID:
        policy=(strength,mode,params)
        d=paired(records,[candidate(r,policy,cut) for r in records])
        if strict_gain(d):
            n=sum(route(r,mode,cut) for r in records)
            # Higher right gain, fewer adapted persons, lower alignment strength,
            # then higher rescue/verification thresholds, fixed lexical tie.
            seen.append((d["2"]["added"]-d["2"]["removed"],-n,-strength,params,mode,policy,d))
    if not seen:return dict(cutoff=cut,policy=None,eligible=0,development=None)
    *_,policy,d=max(seen,key=lambda x:x[:5])
    return dict(cutoff=cut,policy=[policy[0],policy[1],list(policy[2])],eligible=len(seen),development=d)

def audit(records,frozen,required_people=36):
    if frozen["policy"] is None:return dict(empirical=False,statistical=False,reason="no_candidate",comparison=None,bounds=None)
    d=paired(records,[candidate(r,frozen["policy"],frozen["cutoff"]) for r in records])
    bounds={k:dict(people=d[k]["people"],people_new=d[k]["people_new"],
                   upper=cd.upper_binomial(d[k]["people_new"],d[k]["people"],cd.ALPHA)) for k in ("0","1")}
    empirical=strict_gain(d)
    support=len(records)==required_people and all(v["people"]==required_people for v in bounds.values())
    stat=empirical and support and all(v["upper"]<=cd.BUDGET for v in bounds.values())
    reason="passed_research_screen" if stat else ("empirical_failure" if not empirical else "insufficient_support_or_bound")
    return dict(empirical=bool(empirical),statistical=bool(stat),reason=reason,comparison=d,bounds=bounds)

def classify_failures(y,ok,scores,pred,flags):
    """Mutually exclusive decision-level causes of missing true right signals.

    The quality flags are separate, potentially overlapping descriptive evidence.
    A decision category identifies where the pipeline lost a signal, not the
    physiological cause of the EEG pattern.
    """
    right=y==2;good=right&ok;k=scores.argmax(1)
    fail={
      "correct_right":int((right&(pred==2)).sum()),
      "quality_rejected":int((right&~ok).sum()),
      "accepted_wrong_left":int((good&(pred==1)).sum()),
      "fixation_score_dominates":int((good&(pred==-1)&(k==0)).sum()),
      "left_score_dominates_below_threshold":int((good&(pred==-1)&(k==1)).sum()),
      "right_score_below_threshold":int((good&(pred==-1)&(k==2)).sum())
    }
    if sum(fail.values())!=int(right.sum()):raise ValueError("Failure decomposition does not partition right trials")
    q={k:int((right&~ok&flags[:,i]).sum()) for i,k in enumerate(("nonfinite","amplitude","flat"))}
    return dict(total=int(right.sum()),categories=fail,quality_flags=q)

def laterality(z):
    """Post-hoc physiology-inspired descriptive AUC, not training or routing.

    Lower log C3/C4 band power ratio is expected for right vs left imagery;
    AUC is computed with named labels solely for evaluation. Chance=0.5.
    """
    from scipy.stats import rankdata
    c=z["c"][z["ok"]];y=z["y"][z["ok"]]
    a=(y==2);b=(y==1)
    if not a.any() or not b.any():return None
    c3=cd.CHANNELS.index("C3");c4=cd.CHANNELS.index("C4")
    # mu and both beta bands, average over the two segment windows.
    q=np.log(np.maximum(c[:,:,1:,c4,c4],1e-12))-np.log(np.maximum(c[:,:,1:,c3,c3],1e-12))
    score=q.mean((1,2));use=a|b;pos=a[use]
    ranks=rankdata(score[use])
    return float((ranks[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum()))

def ranking_auc(y,ok,scores,negative):
    """Post-hoc score-margin discrimination, valid right vs one true negative."""
    from scipy.stats import rankdata
    use=ok&((y==2)|(y==negative));pos=y[use]==2
    if not pos.any() or pos.all():return None
    margin=scores[use,2]-np.maximum(scores[use,0],scores[use,1])
    ranks=rankdata(margin)
    return float((ranks[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum()))

def threshold_curve(records):
    """Fixed diagnostic cutoffs; never select or promote from these curves."""
    out=[]
    for cutoff in (.50,.60,.70,.80,.90,.95):
        y=np.concatenate([r["y"] for r in records])
        pp=[]
        for r in records:
            p=cd.predict(r["base_scores"],cutoff);p[~r["ok"]]=-1;pp.append(p)
        out.append(dict(threshold=cutoff,counts=cd.counts(y,np.concatenate(pp))))
    return out

def corr(x,y):
    keep=[i for i,(a,b) in enumerate(zip(x,y)) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    if len(keep)<3:return dict(n=len(keep),rho=None)
    a=np.asarray([x[i] for i in keep]);b=np.asarray([y[i] for i in keep])
    if np.ptp(a)==0 or np.ptp(b)==0:return dict(n=len(keep),rho=None)
    return dict(n=len(keep),rho=float(spearmanr(a,b).statistic))

def bootstrap_delta(deltas,draws=5000):
    """Exploratory subject-level bootstrap, not trial independence."""
    d=np.asarray(deltas,float)
    if not len(d):return None
    samples=np.random.default_rng(30).choice(d,(draws,len(d)),replace=True).mean(1)
    return dict(mean=float(d.mean()),lower=float(np.quantile(samples,.025)),upper=float(np.quantile(samples,.975)),people=len(d))
