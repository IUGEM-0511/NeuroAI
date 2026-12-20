"""v0.8 personalized activity heads and causal confidence smoothing.

All fitted parameters and policy choices are frozen before evaluation.
No EEG from an evaluation stream is used for model fitting.
"""
import itertools
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from .command_model import geometric_features, fit_linear, linear_probs, sub
from .reliable_model import fit_reliable, component_probs, ReleaseGate, select_fusion


def fit_adaptive(features, truth):
    """Separate fixation/imagery discrimination from broad nonactionable rejection."""
    truth=np.asarray(truth)
    model=fit_reliable(features, truth)
    use=truth>=0
    if not (truth==0).any():
        raise ValueError("Fixation examples required.")
    model["fixation"]=fit_linear(geometric_features(sub(features,use),model["reference"]),
                                 (truth[use]>0).astype(int),.02)
    return model


def components(features,model):
    risk,tangent,csp=component_probs(features,model)
    fixation=linear_probs(geometric_features(features,model["reference"]),model["fixation"])[:,1]
    return risk,fixation,tangent,csp


def predict_adaptive(features,model,intent_weight,class_risk_weight):
    risk,fix,t,c=components(features,model)
    activity=class_risk_weight*risk+(1-class_risk_weight)*fix
    intent=intent_weight*t+(1-intent_weight)*c
    return np.column_stack((1-activity,activity[:,None]*intent)),risk,fix,intent


def choose_classification(records):
    iw,iv=select_fusion(records)
    results={}
    for w in (0.,.25,.5,.75,1.):
        by_person={}
        for r in records:
            mask=(r["truth"]>=0)&r["ok"]
            if not mask.any():continue
            a=w*r["active"]+(1-w)*r["fixation"]
            intent=iw*r["tangent"]+(1-iw)*r["csp"]
            pred=np.column_stack((1-a,a[:,None]*intent)).argmax(1)
            by_person.setdefault(r["person"],[]).append((r["truth"][mask],pred[mask]))
        vals=[balanced_accuracy_score(np.concatenate([x[0] for x in items]),
                                     np.concatenate([x[1] for x in items]))
              for items in by_person.values()]
        results[str(w)]=float(np.mean(vals))
    w=max(results,key=results.get)
    return iw,float(w),iv,results


class AdaptiveGate:
    """Causal EWMA of scores, with hard reset on invalid data and release-to-rearm."""
    def __init__(self,policy):
        self.policy=dict(policy)
        if not 0<policy["smooth"]<=1 or not 0<=policy["risk_weight"]<=1:
            raise ValueError("Invalid adaptive policy.")
        self.gate=ReleaseGate(policy)
        self.reset()

    def reset(self):
        self.gate.reset()
        self.a=None;self.i=None;self.candidate=0

    def step(self,risk,fixation,intent,valid=True):
        i=np.asarray(intent,dtype=float)
        if (not valid or i.shape!=(4,) or not np.isfinite(i).all() or
                not np.isfinite(risk) or not np.isfinite(fixation)):
            self.a=None;self.i=None;self.candidate=0
            return self.gate.step_candidate(0,False,False)
        p=self.policy
        a=p["risk_weight"]*risk+(1-p["risk_weight"])*fixation
        alpha=p["smooth"]
        self.a=float(a if self.a is None else alpha*a+(1-alpha)*self.a)
        self.i=i.copy() if self.i is None else alpha*i+(1-alpha)*self.i
        j=int(self.i.argmax());margin=self.i[j]-np.partition(self.i,-2)[-2]
        self.candidate=j+1 if self.a>=p["active"] and self.i[j]>=p["intent"] and margin>=p["margin"] else 0
        return self.gate.step_candidate(self.candidate,self.a<=p["release"],True)


def run_adaptive(risk,fix,intent,ok,policy):
    g=AdaptiveGate(policy);codes=[];candidates=[]
    for a,b,i,v in zip(risk,fix,intent,ok):
        codes.append(g.step(a,b,i,bool(v)));candidates.append(g.candidate)
    return np.asarray(codes),np.asarray(candidates)


def policy_grid():
    for w,alpha,a,b,m,d,rel in itertools.product(
            (.5,.75,1.),(.6,1.),(.55,.7,.85,.95),(.4,.5,.6),(.05,.15),(1,2),(.3,.4)):
        yield {"risk_weight":w,"smooth":alpha,"active":a,"intent":b,"margin":m,
               "dwell":d,"release":rel,"release_windows":2,"cooldown":3}


def parallel_counts(records,iw,policies):
    """Vectorize the candidate grid, maintaining causal state separately per policy/run.
    Returns per-person aggregate counts: denominator,event for idle, transition,
    rest, active-correct, active-issued. No labels are passed into decisions.
    """
    n=len(policies);people=sorted({r["person"] for r in records})
    counts={s:np.zeros((n,10),np.int64) for s in people}
    w,alpha,ath,ith,mar,dwell,rel,relwin,cool=[np.array([p[k] for p in policies])
        for k in ("risk_weight","smooth","active","intent","margin","dwell","release","release_windows","cooldown")]
    ids=np.arange(n)
    for r in records:
        i=iw*r["tangent"]+(1-iw)*r["csp"];z=counts[r["person"]]
        pending=np.zeros(n,int);num=pending.copy();wait=pending.copy();low=pending.copy()
        armed=np.ones(n,bool);a=None;it=None
        for risk,fix,prob,v,y in zip(r["active"],r["fixation"],i,r["ok"],r["truth"]):
            ix={0:0,-1:2,-2:4}.get(int(y),6)
            z[:,ix]+=1
            if ix==6:z[:,8]+=1
            if not v:
                a=it=None;pending[:]=0;num[:]=0;low[:]=0;wait=np.maximum(wait-1,0);continue
            current=w*risk+(1-w)*fix
            a=current if a is None else alpha*current+(1-alpha)*a
            it=np.broadcast_to(prob,(n,4)).copy() if it is None else alpha[:,None]*prob+(1-alpha[:,None])*it
            top=it.argmax(1);mx=it[ids,top];m=mx-np.partition(it,-2,axis=1)[:,-2]
            cand=np.where((a>=ath)&(mx>=ith)&(m>=mar),top+1,0)
            low=np.where(a<=rel,low+1,0);armed|=low>=relwin
            ready=(wait==0)&armed&(cand>0)
            num=np.where(ready,np.where(cand==pending,num+1,1),0)
            pending=np.where(ready,cand,0)
            fire=ready&(num>=dwell)
            wait=np.where(fire,cool,np.maximum(wait-1,0));armed&=~fire
            low=np.where(fire,0,low);num=np.where(fire,0,num);pending=np.where(fire,0,pending)
            z[:,ix+1]+=fire&((cand==y) if ix==6 else True)
            if ix==6:z[:,9]+=fire
    return counts


def rates(z):
    v=z[1::2]/np.maximum(z[::2],1)
    return {"idle_event_rate":float(v[0]),"transition_event_rate":float(v[1]),
            "rest_event_rate":float(v[2]),"correct_active_event_rate":float(v[3]),
            "active_issued_rate":float(v[4]),"active_issued_accuracy":float(z[7]/max(z[9],1)),
            "constraints_met":bool(v[0]<=.01 and v[1]<=.02 and v[2]<=.005)}


def rank(z):
    r=rates(z)
    violation=sum(max(r[k]-limit,0) for k,limit in (
        ("idle_event_rate",.01),("transition_event_rate",.02),("rest_event_rate",.005)))
    return (-violation,r["correct_active_event_rate"],r["active_issued_accuracy"],
            -r["idle_event_rate"]-r["transition_event_rate"]-r["rest_event_rate"])


def choose_policies(records,iw):
    """Global T-only selection, then restricted +/-0.15 personalized activity threshold.
    Accept personalization only when aggregate constraints remain satisfied and
    correct-event count on held-out T improves. Tie-break in favor of global.
    """
    policies=list(policy_grid());counts=parallel_counts(records,iw,policies)
    total=sum(counts.values())
    j=max(range(len(policies)),key=lambda k:rank(total[k]))
    base=policies[j]
    neighbors=[k for k,p in enumerate(policies) if abs(p["active"]-base["active"])<=.1500001
        and all(p[x]==base[x] for x in base if x!="active")]
    selected={}
    for s,z in counts.items():
        options=[k for k in neighbors if rates(z[k])["constraints_met"]]
        k=max([j]+options,key=lambda k:(rank(z[k]),k==j))
        selected[s]=k
    personalized=sum(counts[s][k] for s,k in selected.items())
    # A small population T holdout does not justify unconstrained individual tuning.
    if not rates(personalized)["constraints_met"] or personalized[7]<=total[j,7]:
        selected={s:j for s in counts};personalized=total[j]
    return base,{s:policies[k].copy() for s,k in selected.items()},rates(total[j]),rates(personalized),len(policies),sum(k!=j for k in selected.values())
