"""Personal conditional EEG evidence, offline proposed labels only.

The earlier annotated trial budget includes invalid trials; unavailable
budgets fail closed. No task or participant identity is an inference feature.
"""
from collections import defaultdict
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from . import evidence_reliability as er,independent_intent as ii

BUDGETS=(5,10,20,40)
ARMS=("rank_fixed_veto","local_counter","conditional_counter")

def check_partitions(early,held):
    a=set(er.keys(early));b=set(er.keys(held))
    if len(a)!=1 or a!=b:raise ValueError("one matching person and domain")
    if set(early["record"])&set(held["record"]):raise ValueError("record overlap")

def trial_budget(r,budget):
    """Deterministic class/task-balanced round robin of complete earlier trials.

    Within task, order by native session, run, trial. Task tags are used only
    for choosing annotated *calibration* trials, not inference. Invalid windows
    cannot free a trial slot. No test labels enter this function.
    """
    if budget not in BUDGETS:raise ValueError("budget")
    if len(set(er.keys(r)))!=1 or not np.isin(r["y"],[0,1]).all():raise ValueError("one labeled participant")
    groups=defaultdict(list)
    for i,(rec,t) in enumerate(zip(r["record"],r["trial"])):groups[(str(rec),int(t))].append(i)
    by=defaultdict(list)
    for key,inds in groups.items():
        a=np.asarray(inds);y=np.unique(r["y"][a]);task=np.unique(r["task"][a])
        if len(y)!=1 or len(task)!=1:raise ValueError("ambiguous whole-trial labels")
        j=a[0];by[int(y[0]),str(task[0])].append((int(r["session"][j]),int(r["run"][j]),int(r["trial"][j]),key,a))
    for vs in by.values():vs.sort(key=lambda v:v[:4])
    selected=[];counts=[];fold=np.full(len(r["y"]),-1,int)
    for c in (0,1):
        ts=sorted(k for k in by if k[0]==c);n=0;pos={k:0 for k in ts}
        while n<budget:
            moved=False
            for k in ts:
                i=pos[k]
                if i>=len(by[k]):continue
                a=by[k][i][-1];pos[k]+=1;fold[a]=n%2;selected.append(a);n+=1;moved=True
                if n>=budget:break
            if not moved:break
        counts.append(n)
    mask=fold>=0
    return mask,fold,counts

def trial_means(r,x,mask,y=None):
    x=np.asarray(x,float);mask=np.asarray(mask,bool);y=np.asarray(r["y"] if y is None else y)
    if x.ndim!=2 or len(x)!=len(y) or mask.shape!=y.shape or not np.isin(y,[0,1]).all():raise ValueError("trial input")
    groups=defaultdict(list)
    for i in np.flatnonzero(mask):groups[(str(r["record"][i]),int(r["trial"][i]))].append(i)
    v=[];t=[];counts=[0,0]
    for (rec,trial),indices in groups.items():
        a=np.asarray(indices);full=(r["record"]==rec)&(r["trial"]==trial)
        if full.sum()!=len(a):raise ValueError("partial trial selected")
        labels=np.unique(y[a])
        if len(labels)!=1:raise ValueError("mixed label")
        z=x[a];q=np.isfinite(z).all(1)
        if q.any():v.append(z[q].mean(0));t.append(int(labels[0]));counts[int(labels[0])]+=1
    return np.asarray(v,float).reshape(-1,x.shape[1]),np.asarray(t,int),counts

def anchored(r,x,mask,prior,penalty,minimum,target=None):
    """L2 anchored, class-balanced whole-trial logistic. No test access."""
    prior=np.asarray(prior,float);penalty=np.asarray(penalty,float);x=np.asarray(x,float)
    if prior.shape!=(x.shape[1]+1,) or penalty.shape!=prior.shape or (penalty<=0).any() or not np.isfinite(prior).all():raise ValueError("anchor shape")
    X,y,counts=trial_means(r,x,mask,target)
    if min(counts)<minimum:return None,counts
    X=np.c_[X,np.ones(len(X))];w=np.array([min(counts)/counts[k] for k in y])
    def obj(b):
        z=X@b;d=b-prior
        return float(np.sum(w*(np.logaddexp(0,z)-y*z))+.5*np.sum(penalty*d*d)),X.T@(w*(expit(z)-y))+penalty*d
    fit=minimize(obj,prior,jac=True,method="L-BFGS-B",options={"maxiter":300})
    return (fit.x if fit.success and np.isfinite(fit.x).all() else None),counts

def predict(x,b):
    x=np.asarray(x,float);b=np.asarray(b,float)
    if x.ndim!=2 or b.shape!=(x.shape[1]+1,):raise ValueError("prediction shape")
    q=np.isfinite(x).all(1);p=np.full(len(x),np.nan);p[q]=expit(x[q]@b[:-1]+b[-1]);return p

def witness_vectors(head,x):
    return (np.asarray(x,float)-head.scaler.mean_)/head.scaler.scale_

def witness_prior(head):
    return np.r_[head.clf.coef_[0],head.clf.intercept_[0]]

def context_vectors(z,personal,prior):
    """Nuisance features plus bounded personal motor logit and its interaction
    with frozen nuisance evidence. The context is EEG-derived, not task label."""
    p=np.asarray(personal,float);z=np.asarray(z,float);b=np.asarray(prior,float)
    if p.shape!=(len(z),) or b.shape!=(z.shape[1]+1,):raise ValueError("context shape")
    q=np.isfinite(p);c=np.full(len(p),np.nan);c[q]=np.clip(logit(np.clip(p[q],1e-6,1-1e-6)),-4,4)
    n=np.clip(z@b[:-1]+b[-1],-4,4)
    return np.c_[z,c,c*n]

def split_control_labels(r,mask,seed=7901):
    """Diagnostic complete-trial permutation within selected person; not a
    randomization p-value for blocked records."""
    y=r["y"].copy();groups=defaultdict(list)
    for i in np.flatnonzero(mask):groups[(str(r["record"][i]),int(r["trial"][i]))].append(i)
    rows=list(groups.values());v=[y[a[0]] for a in rows]
    for a,label in zip(rows,np.random.default_rng(seed).permutation(v)):y[a]=label
    return y

def fit_person(early,held,models,heads,budget):
    """Personalize on earlier records only; held labels never used to fit.

    Cross-fit personal motor score for rank/context training to avoid fitted
    same-trial spatial score leakage. A failed fold uses frozen shared score.
    Inference uses the final anchored lightweight spatial head.
    """
    check_partitions(early,held)
    legacy,relative,absolute,base=models;rank=heads["rank"];counter=heads["counter"]
    mask,fold,ann=trial_budget(early,budget)
    base_prior=np.r_[base.coef,base.bias];bx=base.vectors(early);bt=base.vectors(held)
    bp=np.r_[np.full(len(base.coef),8.),2.]
    shared_early=base.score(early);shared=base.score(held)
    candidate=er.candidates(legacy.route(held)[0],relative.route(held)[0])
    # Full exact annotated budget, minimum usable trials per class. If
    # unavailable, held labels cannot be added by any local arm.
    minimum=max(3,int(np.ceil(.6*budget)))
    b,counts=anchored(early,bx,mask,base_prior,bp,minimum) if min(ann)==budget else (None,[0,0])
    cf=shared_early.copy();fold_ok=[]
    for f in (0,1):
        if b is None:fold_ok.append(False);continue
        a,ct=anchored(early,bx,mask&(fold!=f),base_prior,bp,2)
        fold_ok.append(a is not None)
        if a is not None:cf[fold==f]=predict(bx[fold==f],a)
    personal=shared if b is None else predict(bt,b)
    rx=witness_vectors(rank,er.rank_features(early,relative,absolute,shared_early,cf))
    rt=witness_vectors(rank,er.rank_features(held,relative,absolute,shared,personal))
    nx=witness_vectors(counter,er.counter_features(early));nt=witness_vectors(counter,er.counter_features(held))
    rp=witness_prior(rank);np0=witness_prior(counter)
    cx=context_vectors(nx,cf,np0);ct=context_vectors(nt,personal,np0);cp=np.r_[np0[:-1],0.,0.,np0[-1]]
    target=1-early["y"];zero=np.full(len(held["y"]),np.nan)
    shared_rank=predict(rt,rp);shared_counter=predict(nt,np0)
    rb=nb=cb=None;rc=nc=cc=[0,0]
    if b is not None:
        rb,rc=anchored(early,rx,mask,rp,np.r_[np.full(len(rp)-1,20.),4.],minimum)
        nb,nc=anchored(early,nx,mask,np0,np.r_[np.full(len(np0)-1,20.),4.],minimum,target)
        cb,cc=anchored(early,cx,mask,cp,np.r_[np.full(len(np0)-1,20.),32.,32.,4.],minimum,target)
    lr=zero.copy() if rb is None else predict(rt,rb)
    nv=zero.copy() if nb is None else predict(nt,nb)
    cv=zero.copy() if cb is None else predict(ct,cb)
    # Return controls at identical budgets, not inference features.
    controls={}
    for kind in ("metadata","pre","shuffle"):
        h=heads[kind];prior=witness_prior(h)
        if kind=="shuffle":
            u=er.rank_features(early,relative,absolute,shared_early,shared_early)
            v=er.rank_features(held,relative,absolute,shared,shared)
            labels=split_control_labels(early,mask)
        else:u=ii.features(early,kind);v=ii.features(held,kind);labels=early["y"]
        u=witness_vectors(h,u);v=witness_vectors(h,v)
        profile=None
        if min(ann)==budget:profile,_=anchored(early,u,mask,prior,np.r_[np.full(len(prior)-1,20.),4.],minimum,labels)
        controls[kind]=predict(v,prior if profile is None else profile)
    return dict(candidate=candidate,shared=shared,personal=personal,shared_rank=shared_rank,shared_counter=shared_counter,
      rank=lr,local_counter=nv,conditional_counter=cv,controls=controls,
      profile=dict(annotated=ann,usable_spatial=counts,usable_rank=rc,usable_counter=nc,usable_context=cc,
          spatial=b is not None,rank=rb is not None,counter=nb is not None,conditional=cb is not None,crossfit_folds=fold_ok,
          conditional_coefficients=None if cb is None else cb[-3:-1].tolist()))

def arm_scores(result,arm):
    if arm not in ARMS:raise ValueError("arm")
    return result["rank"],result["shared_counter" if arm=="rank_fixed_veto" else arm]

def apply(candidate,rank,counter,choice):
    return er.select_additions(candidate,rank,counter,None if choice is None else choice["rank"],None if choice is None else choice["veto"])

def choose(r,candidate,rank,counter,fit_people):
    """Separate historical participant cutoff selection. Fail closed if no
    adequate negative candidate support; no netting, no operational guarantee."""
    q=np.asarray(candidate,bool)&np.isfinite(rank)&np.isfinite(counter)&(r["y"]==0)
    if q.sum()<12 or len(set(er.keys(r)[q]))<2:return None,[]
    return er.choose_cutoffs(r,candidate,rank,counter,fit_people)
