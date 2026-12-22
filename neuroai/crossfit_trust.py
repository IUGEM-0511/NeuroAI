"""v2.6 grouped cross-fitted correctness, hard-negative right-hand guard.

Independent task donors, extra disjoint rest recordings, and empirical
risk/coverage stability. Offline research only; no safety guarantee.
"""
from itertools import product
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .trust_gain import (_features,RiskContext,GRID,VETO,MAX_TIERS,MIN_SUPPORT,_trust_valid)
from .tiered_risk import CLASSES,_groups

GROUPS=((1,2,3),(4,5,6),(7,8,9))
EXTRA_REST=tuple(range(50,60))
VARIANTS=("crossfit","right_guard","stable")
CUTOFFS=(.50,.70,.80,.90,.95)
WEIGHTS=(.35,.35,.20,.10)

def group_of(s):
    matches=[i for i,g in enumerate(GROUPS) if s in g]
    if len(matches)!=1:raise ValueError("Unknown subject.")
    return matches[0]

def donor_pairs(s):
    """Train on group A, score group B, and vice versa. Exclude the target's
    ENTIRE group from both encoder source and donor personal training.
    """
    a,b=[i for i in range(len(GROUPS)) if i!=group_of(s)]
    return ((a,b),(b,a))

def training_rows(records):
    xs=[];ys=[];ss=[]
    for raw,r in records:
        x,s=_features(raw,r);ok=r["ok"];y=np.asarray(r["truth"])[ok]
        if r["group"]>=3:y=np.zeros(len(y),int)
        take=(y>=0)&(r["strata"]>=0)&(np.flatnonzero(ok)%3==0)
        xs.append(x[take]);ys.append(y[take]);ss.append(s[ok][take])
    return tuple(np.concatenate(x) for x in (xs,ys,ss))

def join_rows(rows):
    return tuple(np.concatenate([r[i] for r in rows]) for i in range(3))

def _fit_class(blocks,weights,c,hard=False):
    xx=[];yy=[];ww=[]
    for (x,y,s),weight in zip(blocks,weights):
        if not len(y):continue
        pos=y==c;neg=~pos;w=np.zeros(len(y))
        # Separate fixed mass per block and per target state; all-negative
        # added-rest block is used only as an external background proxy.
        if pos.any():w[pos]=weight*(.5 if neg.any() else 1.)/pos.sum()
        if neg.any():
            mass=weight*(.5 if pos.any() else 1.)
            if hard:
                states=np.unique(y[neg])
                for state in states:
                    m=y==state;h=1.+2.*(s[m,c-1]>=1)
                    w[m]=mass/len(states)*h/h.sum()
            else:w[neg]=mass/neg.sum()
        xx.append(x[:,c-1]);yy.append(pos);ww.append(w)
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww)
    if min(y.sum(),(~y).sum())<MIN_SUPPORT:return None
    w=w*len(w)/w.sum()
    mdl=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=400,solver="lbfgs",random_state=0))
    mdl.fit(x,y,standardscaler__sample_weight=w,logisticregression__sample_weight=w)
    return mdl

def fit_crossfit(donor1,donor2,local,extra):
    """Group-fixed weights; separate group models for stability; right-hand
    specialist balances each true negative class and upweights confusing
    active-expert candidates. Extra rest never fits original expert heads.
    """
    blocks=(donor1,donor2,local,extra)
    models=[_fit_class(blocks,WEIGHTS,c) for c in CLASSES]
    peers=[[_fit_class((b,),(1.,),c) for c in CLASSES] for b in blocks[:2]]
    right=_fit_class(blocks,WEIGHTS,2,hard=True)
    return dict(models=models,peers=peers,right=right,block_counts=[len(b[1]) for b in blocks],
                right_hard_negatives=[int(((b[1]!=2)&(b[2][:,1]>=1)).sum()) for b in blocks])

def _scores(models,x,ok):
    a=np.zeros((len(ok),4))
    for c,m in zip(CLASSES,models):
        if m is not None and len(x):a[ok,c-1]=m.predict_proba(x[:,c-1])[:,1]
    return a

def trust_views(detector,raw,r):
    x,support=_features(raw,r);ok=r["ok"]
    pooled=_scores(detector["models"],x,ok)
    peers=[_scores(m,x,ok) for m in detector["peers"]]
    right=pooled[:,1].copy()
    if detector["right"] is not None and len(x):right[ok]=detector["right"].predict_proba(x[:,1])[:,1]
    quality=np.full(len(ok),-2,int);quality[ok]=r["strata"]
    good=quality>=0
    pooled[~good]=0;support[~good]=0
    for a in peers:a[~good]=0
    guard=pooled.copy();guard[:,1]=np.minimum(pooled[:,1],right);guard[~good]=0
    # Group agreement + same previously completed winner, stratum and
    # continuity. No future or cross-boundary evidence. Right-hand
    # additional specialist margin and two active expert supports.
    winner=guard.argmax(1);agree=(peers[0].argmax(1)==winner)&(peers[1].argmax(1)==winner)&good
    prev=np.zeros(len(ok),bool);prev[1:]=good[1:]&good[:-1]&(quality[1:]==quality[:-1])&(winner[1:]==winner[:-1])
    strict=agree&prev
    full=np.ones_like(support,bool)&good[:,None]
    rg=full.copy()
    margin=guard[:,1]-guard[:,[0,2,3]].max(1)
    rg[:,1]=strict&(winner==1)&(support[:,1]>=2)&(margin>=.05)&(detector["right"] is not None)
    st=rg&strict[:,None]&(support>=2)
    return {"crossfit":(pooled,support,full),"right_guard":(guard,support,rg),"stable":(guard,support,st)}

def _candidate(p,base,occupied,score,support,allow,c,t):
    keep=(base==c)&(score[:,c-1]>=t["veto"])
    if t["rescue"] is None:return keep
    st=np.full(len(base),-2,int);st[p["ok"]]=p["strata"]
    add=(~occupied)&((st==0)|((st==1)&t["shift_enabled"]))&(score.argmax(1)==c-1)&(score[:,c-1]>=t["rescue"])&(support[:,c-1]>=t["support"])&allow[:,c-1]
    return keep|add

def stable_check(ctx,hit,p,method,c):
    r=ctx.check(hit)
    if r is None:return None
    new=hit&~ctx.base&(ctx.y==c)&p["ok"]
    trials=[len(np.unique(p["trial"][new&(p["group"]==k)])) for k in range(3)]
    # For stable arm (all classes) and right-guard (right only), require
    # positive gain in >=2 perturbation conditions and >=2 distinct trials
    # *within one condition* so augmented copies cannot satisfy this alone.
    require=method=="stable" or (method=="right_guard" and c==2)
    if require and (sum(x>0 for x in r["correct_gain"])<2 or max(trials)<2):return None
    return {**r,"new_correct_trials_by_condition":trials}

def thresholds(score,eligible):
    """Fixed grid plus T5-only empirical quantiles of eligible scores.
    Never derive thresholds from audit or evaluation scores.
    """
    vals=score[eligible]
    q=np.quantile(vals,[.50,.65,.75,.85,.90,.95,.98]) if len(vals) else []
    return tuple(sorted({*GRID,*[float(v) for v in q if 0.<v<=1.]},reverse=True))

def _validate_views(p,views):
    if set(views)!=set(VARIANTS):raise ValueError("Missing crossfit views.")
    for score,support,allow in views.values():
        _trust_valid(p,score,support)
        if allow.shape!=score.shape or allow.dtype!=bool:raise ValueError("Invalid stability mask.")

def select_policies(p,base,occupied,views):
    """T5-only thresholds, class-protected candidates; up to 3 frozen per
    class. Compare pooled, right-specific and all-class stability arms.
    """
    _validate_views(p,views);shift=_groups(p)["shift"];out={}
    for m,(score,support,allow) in views.items():
        out[m]={}
        for c in CLASSES:
            ctx=RiskContext(p,base,c);ci=c-1;eligible=(~occupied)&allow[:,ci]&(score.argmax(1)==ci)&(support[:,ci]>=1)
            rescues=(None,*thresholds(score[:,ci],eligible))
            keeps={v:(base==c)&(score[:,ci]>=v) for v in VETO}
            adds={(q,u):_candidate(p,np.full(len(base),-1),occupied,score,support,allow,c,dict(veto=0.,rescue=q,support=u,shift_enabled=shift)) for q,u in product(rescues,(2,1))}
            seen=set();choices=[]
            for v,q,u in product(VETO,rescues,(2,1)):
                hit=keeps[v]|adds[q,u];key=np.packbits(hit).tobytes()
                if key in seen:continue
                seen.add(key)
                r=stable_check(ctx,hit,p,m,c)
                if r is None:continue
                gain=r["correct_gain"];rank=(min(gain),sum(x>0 for x in gain),sum(gain),r["error_reduction"],-r["removed_correct"],-r["added_negative"],-v,q or 0.,u)
                choices.append((rank,dict(veto=v,rescue=q,support=u,shift_enabled=shift,selection=r)))
            choices.sort(key=lambda z:z[0],reverse=True);out[m][str(c)]=[t for _,t in choices[:MAX_TIERS]]
    return out

def audit_policies(p,base,occupied,views,frozen):
    _validate_views(p,views);shift=_groups(p)["shift"];out={}
    for m,(score,support,allow) in views.items():
        out[m]={}
        for c in CLASSES:
            ctx=RiskContext(p,base,c);checked=[]
            for t in frozen[m][str(c)]:
                r=stable_check(ctx,_candidate(p,base,occupied,score,support,allow,c,t),p,m,c) if (not t["shift_enabled"] or shift or t["rescue"] is None) else None
                checked.append({**t,"audit":r,"audit_pass":r is not None})
            pick=next((i for i,t in enumerate(checked) if t["audit_pass"]),None)
            out[m][str(c)]=dict(tiers=checked,selected=pick)
    return out

def decisions(p,base,occupied,views,policies):
    _validate_views(p,views);out={}
    for m,(score,support,allow) in views.items():
        d=base.copy()
        for c in CLASSES:
            row=policies[m][str(c)];i=row["selected"]
            if i is None:continue
            t=row["tiers"][i]
            if not t.get("audit_pass",False):continue
            hit=_candidate(p,base,occupied,score,support,allow,c,t)
            d[(base==c)&~hit]=-1;d[hit]=c
        if ((base>0)&(d>0)&(d!=base)).any() or ((base<0)&occupied&(d>0)).any():raise ValueError("Forbidden relabel or conflict.")
        out[m]=d
    return out

def coverage_curve(score,correct,folds,thresholds=CUTOFFS):
    """Descriptive fixed-threshold reference-positive risk/coverage curve,
    per-fold worst risk, no E threshold selection or independence claim.
    """
    score=np.asarray(score);correct=np.asarray(correct,bool);folds=np.asarray(folds)
    if score.shape!=correct.shape or score.shape!=folds.shape or not np.isfinite(score).all():raise ValueError("Invalid diagnostic.")
    out=[]
    for q in thresholds:
        take=score>=q;n=int(take.sum());wrong=int((take&~correct).sum())
        per=[(int((take&(folds==f)).sum()),int((take&~correct&(folds==f)).sum())) for f in np.unique(folds)]
        supported=[w/a for a,w in per if a>=5]
        out.append(dict(threshold=q,n=n,wrong=wrong,coverage=n/len(score) if len(score) else None,risk=wrong/n if n else None,
                        supported_folds=len(supported),worst_fold_risk=max(supported) if supported else None))
    return out
