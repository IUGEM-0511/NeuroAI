"""Paired neural evidence and date-disjoint reliability audits (offline only)."""
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import independent_intent as ii, personal_reliability as pr, stability as st

ARMS=("pre","post","delta","residual","invariant","nuisance","shuffle")
def spatial(p):
    p=np.asarray(p,float)
    if p.ndim!=3 or p.shape[1:]!=(7,5):raise ValueError("physical seven-channel power")
    return np.c_[ii.central(p[:,:3]),p[:,:3].mean(1)-p[:,3:].mean(1)]

def paired(cur,ref):
    a,b=spatial(cur),spatial(ref)
    q=np.isfinite(cur).all((1,2))&np.isfinite(ref).all((1,2))
    x=np.c_[b,a,a-b,(cur[:,3:]-ref[:,3:]).reshape(len(a),20)]
    x[~q]=np.nan
    return x

def split(x):
    return tuple(x[:,i:i+20] for i in (0,20,40,60))

def persons(r):
    for p in np.unique(r["person"]):yield ii.subset(r,r["person"]==p)

def collect(groups):
    xs=[];ys=[];ws=[];contexts=[]
    for r in groups:
        for person in persons(r):
            x=paired(person["power"],person["reference"])
            z,y,c=pr.trial_means(person,x,np.ones(len(x),bool))
            if min(c)<3:continue
            xs.append(z);ys.append(y);ws.append(np.array([1/(2*c[k]) for k in y]))
            if "OSA" in person["task"]:
                for cond in ("MI","MIOSA"):
                    for date in np.unique(person["session"]):
                        q=np.isin(person["task"],[cond,"OSA"])&(person["session"]==date)
                        a,b,n=pr.trial_means(person,x,q)
                        if min(n)>=3:contexts.append((cond,a,b))
    if not xs:raise ValueError("no complete paired training trials")
    x,y,w=np.concatenate(xs),np.concatenate(ys),np.concatenate(ws)
    return x,y,w*len(w)/w.sum(),contexts

class Head:
    def __init__(self,owner,arm,weight=None):
        self.owner,self.arm,self.weight=owner,arm,weight
    def fit(self,x,y,w):
        self.scaler=StandardScaler().fit(x,sample_weight=w)
        z=self.transform(x)
        m=LogisticRegression(C=.025,max_iter=500,random_state=81).fit(z,y,sample_weight=w)
        self.coef=m.coef_[0];self.bias=float(m.intercept_[0]);return self
    def transform(self,x):
        z=(x-self.scaler.mean_)/self.scaler.scale_
        return z if self.weight is None else z*self.weight
    def vectors(self,r):
        x=paired(r["power"],r["reference"])
        return self.transform(self.owner.arm(x,self.arm))
    def score(self,r):return pr.predict(self.vectors(r),np.r_[self.coef,self.bias])

class Evidence:
    def arm(self,x,name):
        pre,post,delta,nuis=split(x)
        if name=="pre":return pre
        if name=="post":return post
        if name in ("delta","shuffle"):return delta
        if name=="nuisance":return nuis
        if name not in ("residual","invariant"):raise ValueError("arm")
        z=np.c_[pre,nuis];q=np.isfinite(z).all(1)
        out=np.full_like(delta,np.nan);
        if q.any():out[q]=delta[q]-self.ridge.predict(self.ridge_scaler.transform(z[q]))
        return out
    def fit(self,groups):
        x,y,w,contexts=collect(groups)
        pre,_,delta,nuis=split(x);z=np.c_[pre,nuis];q=y==0
        # Fit conditional expected changes using only historical nonmotor trials.
        self.ridge_scaler=StandardScaler().fit(z[q],sample_weight=w[q])
        self.ridge=Ridge(alpha=20).fit(self.ridge_scaler.transform(z[q]),delta[q],sample_weight=w[q])
        effects={k:[] for k in ("MI","MIOSA")}
        for k,a,b in contexts:
            v=self.arm(a,"residual");l,h=v[b==0],v[b==1]
            effects[k].append((h.mean(0)-l.mean(0))/np.maximum(np.sqrt((h.var(0)+l.var(0))/2),.5))
        if all(effects.values()):
            a,b=(np.median(effects[k],axis=0) for k in ("MI","MIOSA"))
            weight=.25+.75*st.agreement(a,b)
        else:weight=np.full(20,.25)
        self.weight=weight;self.context_counts={k:len(v) for k,v in effects.items()}
        self.training_counts=[int((y==k).sum()) for k in (0,1)];self.heads={}
        # Shuffle whole-trial targets independently within each participant's
        # pooled records. A scale-null diagnostic, not a valid blocked-task p-value.
        rng=np.random.default_rng(810);shuffled=[]
        for r in groups:
            for person in persons(r):
                v=paired(person["power"],person["reference"])
                _,a,c=pr.trial_means(person,v,np.ones(len(v),bool))
                if min(c)>=3:shuffled.extend(rng.permutation(a))
        for k in ARMS:
            self.heads[k]=Head(self,k,weight if k=="invariant" else None).fit(self.arm(x,k),np.array(shuffled) if k=="shuffle" else y,w)
        return self
    def scores(self,r):
        rows={k:h.score(r) for k,h in self.heads.items()}
        if "pre_early" in r:
            for name,cur,ref in (("sham","pre_late","pre_early"),("late","post_late","reference")):
                x=dict(r,power=r[cur],reference=r[ref]);rows[name]=self.heads["invariant"].score(x)
        return rows

def date_selection(early,monitors,head):
    prior=np.r_[head.coef,head.bias];shared=st.Profile(prior)
    info=dict(reason="requires_two_monitor_dates",budget=0,train_spent=[0,0],monitor_costs=[],attempts={},first_date_pass=False,first_date_budget=0,first_date_failure_count=0)
    if len(monitors)!=2:return shared,info,shared
    dates=[int(np.unique(r["session"])[0]) for r in [early,*monitors]]
    if any(len(np.unique(r["session"]))!=1 for r in [early,*monitors]) or dates!=sorted(set(dates)):raise ValueError("distinct chronological dates required")
    for i,a in enumerate([early,*monitors]):
        for b in [early,*monitors][i+1:]:pr.check_partitions(a,b)
    val=[]
    for m in monitors:
        q,_,ann=pr.trial_budget(m,10);v=ii.subset(m,q);x=head.vectors(v)
        score=st.metrics(v,shared.score(x));info["monitor_costs"].append(ann);val.append((v,x,score))
    info["shared"]=[a[2] for a in val]
    if any(min(a)!=10 for a in info["monitor_costs"]):info["reason"]="incomplete_monitor";return shared,info,shared
    first=shared;winner=shared;info["reason"]="no_repeatable_gain"
    for budget in st.BUDGETS:
        profile,meta=st.fit_profile(early,head.vectors(early),prior,budget,"stable")
        info["train_spent"]=meta["annotated"]
        if profile is None:info["attempts"][str(budget)]={"metadata":meta};continue
        scores=[st.metrics(v,profile.score(x)) for v,x,s in val]
        passed=[st.adequate(m,s) for m,(_,_,s) in zip(scores,val)]
        info["attempts"][str(budget)]={"metadata":meta,"metrics":scores,"pass":passed}
        if passed[0] and not info["first_date_pass"]:
            first=profile;info["first_date_pass"]=True;info["first_date_budget"]=budget
        if passed[0] and not passed[1]:info["first_date_failure_count"]+=1
        if all(passed):
            winner=profile;info.update(reason="repeatable_monitor_gain",budget=budget);break
    return winner,info,first
