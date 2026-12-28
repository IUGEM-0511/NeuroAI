"""Independent trial-stage probes. Offline research; no command-release API."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,confusion_matrix
from . import temporal_deconfound as td

def subset(r,m):return {k:v[m] for k,v in r.items()}

def weights(y,p):
    y,p=np.asarray(y),np.asarray(p);w=np.zeros(len(y))
    for i in np.unique(p):
        q=p==i
        for k in np.unique(y[q]):
            z=q&(y==k);w[z]=1/(len(np.unique(y[q]))*z.sum())
    return w*len(w)/w.sum()

class Probe:
    """Light regularized logistic; standardize using fitting participants only."""
    def fit(self,x,y,p):
        q=np.isfinite(x).all(1);y,p=np.asarray(y),np.asarray(p)
        if len(set(y[q]))<2:raise ValueError("missing training class")
        w=weights(y[q],p[q]);self.scaler=StandardScaler().fit(x[q],sample_weight=w)
        self.model=LogisticRegression(C=.025,max_iter=500,random_state=82).fit(self.scaler.transform(x[q]),y[q],sample_weight=w)
        self.classes=self.model.classes_;return self
    def prob(self,x):
        q=np.isfinite(x).all(1);o=np.full((len(x),len(self.classes)),np.nan)
        if q.any():o[q]=self.model.predict_proba(self.scaler.transform(x[q]))
        return o
    def score(self,x,label):
        idx=np.flatnonzero(self.classes==label)
        if len(idx)!=1:raise ValueError("unknown class")
        return self.prob(x)[:,idx[0]]

class ConditionalResidual:
    """Apply v8.1 nonmotor-conditioned paired ridge structure, not causal removal."""
    def fit(self,cur,ref,nonmotor,p):
        z=td.paired(cur,ref);pre,_,delta,nuis=td.split(z);x=np.c_[pre,nuis]
        q=np.asarray(nonmotor,bool)&np.isfinite(z).all(1)
        if q.sum()<12 or len(set(np.asarray(p)[q]))<2:raise ValueError("insufficient independent nonmotor fit")
        w=weights(np.zeros(q.sum(),int),np.asarray(p)[q])
        self.scaler=StandardScaler().fit(x[q],sample_weight=w)
        self.ridge=Ridge(alpha=20).fit(self.scaler.transform(x[q]),delta[q],sample_weight=w)
        return self
    def vectors(self,cur,ref):
        z=td.paired(cur,ref);pre,_,delta,nuis=td.split(z);x=np.c_[pre,nuis];q=np.isfinite(z).all(1)
        o=np.full_like(delta,np.nan)
        if q.any():o[q]=delta[q]-self.ridge.predict(self.scaler.transform(x[q]))
        return o

def complete(r):return np.isfinite(r["windows"]).all((1,2,3))
def split_people(r,fit,held):
    if set(fit)&set(held) or set(np.unique(r["person"]))!=set(fit)|set(held):raise ValueError("participant overlap/incomplete cohort")
    return subset(r,np.isin(r["person"],fit)),subset(r,np.isin(r["person"],held))

def binary(y,s,p):
    y,s,p=np.asarray(y,int),np.asarray(s,float),np.asarray(p);rows=[]
    if not (len(y)==len(s)==len(p)) or not np.isin(y,[0,1]).all():raise ValueError("binary label")
    for i in np.unique(p):
        q=(p==i)&np.isfinite(s);a,b=y[q],s[q]
        if min((a==0).sum(),(a==1).sum())<3:continue
        rows.append(dict(person=int(i),auc=float(roc_auc_score(a,b)),recall=float((b[a==1]>=.5).mean()),false_positive=float((b[a==0]>=.5).mean()),
            brier=float((((1-b[a==1])**2).mean()+(b[a==0]**2).mean())/2),positive=int((a==1).sum()),negative=int((a==0).sum())))
    return dict(people=len(rows),**{k:float(np.mean([a[k] for a in rows])) if rows else None for k in ("auc","recall","false_positive","brier")},per_person=rows)

def compare_binary(train,test,target,negative,phase,ref_phase=None,residual=False):
    def trim(r):return subset(r,np.isin(r["condition"],[target,*negative])&complete(r))
    tr,te=trim(train),trim(test);yt=tr["condition"]==target;y=te["condition"]==target
    cur=tr["windows"][:,phase];c=te["windows"][:,phase]
    if ref_phase is None:x=td.spatial(cur);z=td.spatial(c)
    else:
        ref=tr["windows"][:,ref_phase];b=te["windows"][:,ref_phase]
        if residual:
            head=ConditionalResidual().fit(cur,ref,~yt,tr["person"]);x=head.vectors(cur,ref);z=head.vectors(c,b)
        else:x=td.spatial(cur)-td.spatial(ref);z=td.spatial(c)-td.spatial(b)
    return binary(y,Probe().fit(x,yt.astype(int),tr["person"]).score(z,1),te["person"])

def stage_rows(r,phase_map):
    # No source, participant, trial, chronology or label metadata in features.
    x=[];y=[];p=[]
    for phase,label,conditions in phase_map:
        q=np.isin(r["condition"],conditions)&complete(r)
        x.append(td.spatial(r["windows"][q,phase]));y.extend([label]*q.sum());p.extend(r["person"][q])
    return np.concatenate(x),np.asarray(y),np.asarray(p)

def multiclass(train,test,phase_map):
    x,y,p=stage_rows(train,phase_map);v,z,u=stage_rows(test,phase_map);m=Probe().fit(x,y,p)
    score=m.prob(v);q=np.isfinite(score).all(1);guess=m.classes[score[q].argmax(1)]
    per=[]
    for k in np.unique(u[q]):
        b=u[q]==k
        if set(z[q][b])!=set(m.classes):continue
        per.append(dict(person=int(k),balanced_accuracy=float(balanced_accuracy_score(z[q][b],guess[b]))))
    return m,dict(classes=m.classes.tolist(),confusion=confusion_matrix(z[q],guess,labels=m.classes).tolist(),n=int(q.sum()),
        people=len(per),balanced_accuracy=float(np.mean([a["balanced_accuracy"] for a in per])) if per else None,per_person=per)

def stage_acceptance(model,r,phase,label):
    q=complete(r);s=model.prob(td.spatial(r["windows"][q,phase]));pred=model.classes[np.argmax(s,axis=1)];k=r["condition"][q]
    return {str(c):dict(accepted=int(((pred==label)&(k==c)).sum()),eligible=int((k==c).sum())) for c in np.unique(k)}

def go_analysis(a,b):
    cond=("go","nogo","cue_only")
    m,st=multiclass(a,b,[(0,"precue",cond),(1,"anticipation",cond),(2,"executed",("go",))])
    out=dict(stage=st,executed_proxy_post=stage_acceptance(m,b,2,"executed"),
        future_go_precue=compare_binary(a,b,"go",["nogo"],0),future_go_anticipation=compare_binary(a,b,"go",["nogo"],1),
        go_target_absolute=compare_binary(a,b,"go",["nogo"],2),
        go_target_delta=compare_binary(a,b,"go",["nogo"],2,1),
        go_target_residual=compare_binary(a,b,"go",["nogo"],2,1,True))
    # Cue-only trials serve as no-response control, not identical posttarget stimulus.
    return out

def wair_analysis(a,b):
    cond=("execution","rest")
    _,st=multiclass(a,b,[(0,"early_pre",("execution",)),(1,"near_pre",("execution",)),(2,"execution",("execution",)),(2,"rest",("rest",))])
    out=dict(stage=st,early=compare_binary(a,b,"execution",["rest"],0),near=compare_binary(a,b,"execution",["rest"],1),
        post_absolute=compare_binary(a,b,"execution",["rest"],2),post_delta=compare_binary(a,b,"execution",["rest"],2,0),
        post_residual=compare_binary(a,b,"execution",["rest"],2,0,True))
    # Fit post-onset detector only, transfer it to near-onset and late pre, never re-fit on test.
    tr,te=subset(a,complete(a)),subset(b,complete(b));y=tr["condition"]=="execution";v=te["condition"]=="execution"
    h=ConditionalResidual().fit(tr["windows"][:,2],tr["windows"][:,0],~y,tr["person"])
    m=Probe().fit(h.vectors(tr["windows"][:,2],tr["windows"][:,0]),y.astype(int),tr["person"])
    out["post_residual_transferred_pre"]=binary(v,m.score(h.vectors(te["windows"][:,1],te["windows"][:,0]),1),te["person"])
    return out

def moving_analysis(a,b):
    m,st=multiclass(a,b,[(1,c,(c,)) for c in ("rest","imagery","execution")])
    out=dict(stage=st,execution_proxy=stage_acceptance(m,b,1,"execution"))
    for k in range(3):
        out[f"execution_vs_imagery_{k}"]=compare_binary(a,b,"execution",["imagery"],k)
        out[f"imagery_vs_rest_{k}"]=compare_binary(a,b,"imagery",["rest"],k)
    # Estimate expected change from rest only; imagery is not treated as rest.
    tr,te=subset(a,complete(a)),subset(b,complete(b))
    h=ConditionalResidual().fit(tr["windows"][:,2],tr["windows"][:,0],tr["condition"]=="rest",tr["person"])
    q=np.isin(tr["condition"],["imagery","execution"]);z=np.isin(te["condition"],["imagery","execution"])
    x=h.vectors(tr["windows"][:,2],tr["windows"][:,0]);v=h.vectors(te["windows"][:,2],te["windows"][:,0])
    model=Probe().fit(x[q],(tr["condition"][q]=="execution").astype(int),tr["person"][q])
    out["execution_vs_imagery_residual"]=binary(te["condition"][z]=="execution",model.score(v[z],1),te["person"][z])
    return out
