"""v2.7 offline cross-dataset hand evidence and conservative incremental risk."""
from itertools import product
import numpy as np
from scipy.stats import beta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

TRAIN=tuple(range(1,19))
AUDIT=tuple(range(19,31))
TEST=tuple(range(31,37))
RUNS=(4,8,12)
THRESHOLDS=(.50,.60,.70,.80,.90,.95)
# Simultaneous one-sided 95% across source cutoffs and observed negative classes.
ALPHA=.05/(len(THRESHOLDS)*2)
# Research screening budget, conditional on independent exchangeable people.
# This is NOT an equivalence margin for zero incremental BNCI risk.
EXTERNAL_BUDGET=.10
METHODS=("transfer_candidate","transfer_empirical","transfer_stat")
GRID=tuple(product(THRESHOLDS,(.50,.65,.80),(.65,.80,.90)))
EXPLORATORY=(.50,.50,.65)

def upper_binomial(k,n,alpha=.05):
    """Clopper-Pearson exact one-sided bound; sample units must be independent."""
    if not isinstance(k,(int,np.integer)) or not isinstance(n,(int,np.integer)) or not 0<=k<=n or not 0<alpha<1:
        raise ValueError("Invalid binomial inputs.")
    if n==0 or k==n:return 1.
    return float(beta.ppf(1-alpha,k+1,n-k))

def feature_rows(records):
    xs=[];ys=[]
    for r in records:
        y=np.asarray(r["truth"])[r["ok"]];x=np.asarray(r["hand"])
        if len(x)!=len(y):raise ValueError("Hand feature alignment.")
        keep=y>=0;xs.append(x[keep]);ys.append(y[keep])
    return np.concatenate(xs),np.concatenate(ys)

def fit_heads(blocks,weights):
    """Two class-balanced one-v-rest heads; fix domain/participant mass.
    A negative label receives equal weight to other known negative classes,
    not proportional to their window count. No target E information.
    """
    if len(blocks)!=len(weights) or not blocks or min(weights)<=0:raise ValueError("Invalid training blocks.")
    models=[]
    for c in (1,2):
        xx=[];yy=[];ww=[]
        for (x,y),mass in zip(blocks,weights):
            if len(x)!=len(y) or x.ndim!=2 or not np.isfinite(x).all():raise ValueError("Invalid features.")
            pos=y==c;neg=~pos
            if not len(y):continue
            w=np.zeros(len(y))
            if pos.any():w[pos]=mass*(.5 if neg.any() else 1.)/pos.sum()
            if neg.any():
                states=np.unique(y[neg])
                for s in states:
                    q=y==s;w[q]=mass*(.5 if pos.any() else 1.)/len(states)/q.sum()
            xx.append(x);yy.append(pos);ww.append(w)
        x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww)
        if min(y.sum(),(~y).sum())<10:raise ValueError("Insufficient hand labels.")
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.10,max_iter=400,random_state=0))
        w*=len(w)/w.sum()
        m.fit(x,y,standardscaler__sample_weight=w,logisticregression__sample_weight=w);models.append(m)
    return tuple(models)

def scores(models,x,ok):
    ok=np.asarray(ok,bool);x=np.asarray(x)
    if x.ndim!=2 or len(x)!=ok.sum():raise ValueError("Hand feature alignment.")
    a=np.zeros((len(ok),2))
    if len(x):
        for j,m in enumerate(models):a[ok,j]=m.predict_proba(x)[:,1]
    return a

def right_source(a,q):
    return (a[:,1]>a[:,0])&(a[:,1]>=q)

def source_audit(records,models):
    """No fitting or cutoff selection. One adverse-event bit per independent
    person, per *true* negative class. Missing class = no denominator.
    """
    people=sorted({r["person"] for r in records})
    out={}
    for q in THRESHOLDS:
        row={}
        for c in (0,1):
            events=[]
            for s in people:
                rr=[r for r in records if r["person"]==s]
                include=[r for r in rr if (r["truth"]==c).any()]
                if not include:continue
                events.append(any((right_source(scores(models,r["hand"],r["ok"]),q)&(r["truth"]==c)).any() for r in include))
            n=len(events);k=int(sum(events));row[str(c)]=dict(people=n,people_with_false_right=k,upper=upper_binomial(k,n,ALPHA))
        out[str(q)]=dict(by_true=row,passed=all(z["people"]>0 and z["upper"]<=EXTERNAL_BUDGET for z in row.values()))
    return out

def candidate(q,baseline,occupied,source,pooled,trust,support,cutoffs):
    """Right-only additive decision. Past completed window, no future data,
    no overwrite / conflict rescue, no gross shift/no missing-window carry.
    All scores are discrimination rankings, not calibrated probabilities.
    """
    n=len(baseline);st=np.full(n,-2,int);st[q["ok"]]=q["strata"]
    if any(len(a)!=n for a in (occupied,source,pooled,trust,support,st)):raise ValueError("Mismatched timeline.")
    a,b,c=cutoffs
    good=(st>=0)&right_source(source,a)&right_source(pooled,b)&(trust.argmax(1)==1)&(trust[:,1]>=c)&(support[:,1]>=1)
    history=np.r_[False,good[:-1]]&(st==np.r_[-2,st[:-1]])
    return (baseline<0)&~occupied&good&history

def apply_add(baseline,hit):
    d=np.asarray(baseline).copy();hit=np.asarray(hit,bool)
    if d.shape!=hit.shape or (hit&(d>=0)).any():raise ValueError("Attempted overwrite.")
    d[hit]=2
    return d

def additions(rows,cutoffs):
    """Count incremental errors, not net cancellations. Unknown transitions
    are reported but never treated as positive labels or verified negatives.
    Augmented conditions share trial identity: count separately by condition.
    """
    correct=np.zeros(3,int);wrong=np.zeros((3,5),int);trials=[set() for _ in range(3)]
    rest_false=unknown=0;rest_by_record=[]
    for j,r in enumerate(rows):
        hit=candidate(r,r["base"],r["occupied"],r["source"],r["pooled"],r["trust"],r["support"],cutoffs)
        if r["group"]>=3:
            n=int(hit.sum());rest_false+=n;rest_by_record.append(n);continue
        c=r["group"];y=r["truth"];good=hit&(y==2)
        correct[c]+=int(good.sum());unknown+=int((hit&(y<0)).sum())
        for k in (0,1,3,4):wrong[c,k]+=int((hit&(y==k)).sum())
        trials[c].update((j,int(t)) for t in np.unique(r["trial"][good]) if t>=0)
    return dict(correct=correct.tolist(),wrong_by_condition_and_true=wrong.tolist(),rest_false=rest_false,rest_by_record=rest_by_record,
                unknown_additions=unknown,correct_trials=[len(t) for t in trials])

def empirical_pass(z):
    return not np.asarray(z["wrong_by_condition_and_true"]).any() and z["rest_false"]==0 and sum(v>0 for v in z["correct"])>=2 and max(z["correct_trials"])>=2

def select(rows):
    best=None
    for k in GRID:
        z=additions(rows,k)
        if empirical_pass(z):
            rank=(sum(z["correct"]),min(z["correct"]),sum(z["correct_trials"]),*k)
            if best is None or rank>best[0]:best=(rank,k,z)
    return (None,None) if best is None else (best[1],best[2])

def audit(rows,frozen,source_bounds):
    if frozen is None:return dict(gate=None,audit=None,empirical=False,stat=False)
    z=additions(rows,frozen);ok=empirical_pass(z)
    return dict(gate=list(frozen),audit=z,empirical=ok,stat=ok and source_bounds[str(frozen[0])]["passed"])

def external_decisions(a,threshold):
    d=np.full(len(a),-1,int)
    ix=(a.max(1)>=threshold)&(a[:,0]!=a[:,1]);d[ix]=1+a[ix].argmax(1)
    return d
