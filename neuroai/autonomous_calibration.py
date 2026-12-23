"""Stage-wise, budgeted pool-based personalization with independent confirmation.

All selection uses day-one scores/features and explicitly queried trial labels.
The shared decoder is immutable. Confirmation labels are reserved and never
used to fit or select candidates. Research offline replay; no hardware output.
"""
from dataclasses import dataclass
import numpy as np
from . import fewshot_personal as f

STAGES=f.STAGES
MAX_BUDGET=40
DIAG=8
CONFIRM=8
POOL=80
BATCH=4
MIN_GAIN=.02
MAX_HARM=.05
ADEQUATE=.48
MODES=("bias_only","shared_residual","personal_spatial")
POLICIES=("active","chronological","random","pooled_active")

def loss_by_class(y,p,trial):
    """Equal weight per trial within class; multiple windows cannot count twice."""
    p=np.clip(p,1e-5,1-1e-5)
    losses=np.where(y,-np.log(p),-np.log1p(-p))
    vals=[]
    for k in (False,True):
        q=y==k; ids=np.unique(trial[q])
        if len(ids)<2:return None
        vals.append(np.mean([losses[q&(trial==t)].mean() for t in ids]))
    return np.array(vals)

def acceptable(base,updated):
    if base is None or updated is None:return False
    d=updated-base
    return bool(d.mean()<=-MIN_GAIN and d.max()<=MAX_HARM)

@dataclass
class Head:
    stage:str
    kind:str
    residual:object
    filters:np.ndarray
    def score(self,c,s):
        return self.residual.score(f.project_csp(c,self.filters,self.stage),s)

def fit_head(source,c,y,s,trial,stage,kind):
    q,l=f.stage_labels(y,stage)
    if min(len(np.unique(trial[q&l])),len(np.unique(trial[q&~l])))<2:return None
    w=f.filters(f.personal_means(source.means[stage],c,y,stage)) if kind=="personal_spatial" else source.filters[stage]
    h=f.Residual(f.project_csp(c[q],w,stage),l[q],s[q],kind)
    return Head(stage,kind,h,w) if h.enabled else None

def stage_loss(stage,y,p,trial):
    q,l=f.stage_labels(y,stage)
    return loss_by_class(l[q],p[q],trial[q])

class Oracle:
    """Replay annotation oracle: only the query() method reveals labels."""
    def __init__(self,trial,y,budget):
        self._trial=np.asarray(trial);self._y=np.asarray(y)
        self.budget=int(budget);self.asked=set()
        if self._trial.shape!=self._y.shape or not 0<=self.budget<=MAX_BUDGET:raise ValueError("Invalid oracle")
    def query(self,ids):
        a=set(map(int,ids))
        if not a.issubset(set(self._trial)):raise ValueError("Unknown trial")
        if len(self.asked|a)>self.budget:raise ValueError("Budget exceeded")
        self.asked|=a
        q=np.isin(self._trial,list(a))
        return q,self._y[q].copy()

def choose(pool,trial,ok,s,feature,stage,history,policy,rng):
    """No labels accepted here. Uncertainty + coverage of predicted strata + diversity."""
    pool=np.asarray(pool,int)
    if not len(pool):raise ValueError("Exhausted pool")
    if policy=="chronological":return int(pool[0])
    if policy=="random":return int(rng.choice(pool))
    if policy!="active":raise ValueError("Unknown selection policy")
    j=STAGES.index(stage);v=[]
    past=[np.mean(feature[(trial==t)&ok],axis=0) for t in history if ((trial==t)&ok).any()]
    prev=[float(s[(trial==t)&ok,j].mean()) for t in history if ((trial==t)&ok).any()]
    for t in pool:
        q=(trial==t)&ok
        if not q.any():v.append(-np.inf);continue
        p=s[q,j];unc=(1-2*np.abs(p-.5)).mean()
        # Prioritize plausible target-hand or motor trials without inspecting labels.
        relevance=(.3+.7*(s[q,0]*s[q,2]).mean()) if stage=="hand" else (.3+.7*s[q,0].mean()) if stage=="target" else 1.
        x=feature[q].mean(0)
        div=min((np.linalg.norm(x-u)/np.sqrt(len(x)) for u in past),default=1.)
        diversity=min(div,1.)
        pred=float(p.mean())>=.5
        balance=1.-np.mean([(z>=.5)==pred for z in prev]) if prev else .5
        v.append(relevance*(.55*unc+.25*diversity+.20*balance))
    return int(pool[np.argmax(v)])

class Autonomous:
    def __init__(self,source,day1,budget=40,policy="active",shared_scores=None):
        if not DIAG+CONFIRM<=budget<=MAX_BUDGET or policy not in POLICIES:raise ValueError("Invalid autonomous configuration")
        self.heads={};self.enabled={k:False for k in STAGES};self.stage_trials={k:[] for k in STAGES}
        self.trace=[];self.reasons={k:"unassessed" for k in STAGES};self.stage_mode={k:"shared" for k in STAGES}
        self.policy=policy;self.budget=budget;self.pooled=policy=="pooled_active";self.fit_trials={k:0 for k in STAGES}
        trial=np.asarray(day1["trial"]);ok=f.usable(day1);ids=np.unique(trial)[:POOL]
        diag_ids=ids[:DIAG];confirm_ids=ids[DIAG:DIAG+CONFIRM];pool=ids[DIAG+CONFIRM:]
        oracle=Oracle(trial,day1["y"],budget)
        mask,labels=oracle.query(diag_ids)
        known=np.full(len(trial),-999,int);known[mask]=labels
        scores=source.score(day1) if shared_scores is None else np.asarray(shared_scores)
        if scores.shape!=(len(trial),3):raise ValueError("Score mismatch")
        c=f.aligned(day1,ok);s=scores[ok];tt=trial[ok]
        # Features for diversity use only unlabeled EEG and source filters.
        feat=np.zeros((len(trial),3))
        feat[ok]=np.log(np.maximum(np.trace(c,axis1=-2,axis2=-1),1e-12)).mean(1)[:,:3]
        if ok.any():
            feat[ok]=(feat[ok]-np.median(feat[ok],axis=0))/np.maximum(np.std(feat[ok],axis=0),.25)
        d=np.isin(tt,diag_ids);dy=known[ok][d];base={};best={};need={};stalled={}
        for j,k in enumerate(STAGES):
            base[k]=stage_loss(k,dy,s[d,j],tt[d])
            if base[k] is None:
                self.reasons[k]="diagnosis_missing_class";continue
            if base[k].max()<=ADEQUATE:
                self.reasons[k]="shared_adequate";continue
            need[k]=float(base[k].mean());stalled[k]=0
            self.reasons[k]="eligible"
        # Reserve confirmation labels rather than borrowing them for fitting.
        while need and len(oracle.asked)+len(confirm_ids)<budget:
            k=max(need,key=lambda a:(need[a]/(1+len(self.stage_trials[a])/8),-STAGES.index(a)))
            j=STAGES.index(k);n=min(BATCH,budget-len(oracle.asked)-len(confirm_ids));picked=[]
            for _ in range(n):
                available=np.array([t for t in pool if t not in oracle.asked and ((trial==t)&ok).any()])
                if not len(available):break
                history=sorted(t for v in self.stage_trials.values() for t in v) if self.pooled else self.stage_trials[k]
                t=choose(available,trial,ok,scores,feat,k,history,"active" if self.pooled else policy,np.random.default_rng(4000+len(oracle.asked)))
                q,y=oracle.query([t]);known[q]=y;self.stage_trials[k].append(t);picked.append(t)
            if not picked:self.reasons[k]="pool_exhausted";del need[k];continue
            # Exploratory pooled variant reuses one acquired annotation across
            # all still-eligible heads; the acquisition charge is never duplicated.
            targets=list(need) if self.pooled else [k]
            pooled_ids=sorted(t for v in self.stage_trials.values() for t in v)
            for k2 in targets:
                j2=STAGES.index(k2);fit_ids=pooled_ids if self.pooled else self.stage_trials[k2]
                q=np.isin(tt,fit_ids);y=known[ok][q]
                self.fit_trials[k2]=len(fit_ids)
                candidates=[]
                for kind in MODES:
                    h=fit_head(source,c[q],y,s[q,j2],tt[q],k2,kind)
                    if h is None:continue
                    v=stage_loss(k2,dy,h.score(c[d],s[d,j2]),tt[d])
                    if acceptable(base[k2],v):candidates.append((float(v.mean()),kind,h,v))
                old=best.get(k2)
                if candidates:
                    val,kind,h,v=min(candidates,key=lambda z:(z[0],MODES.index(z[1])))
                    if old is None or val<old[0]-.005:
                        best[k2]=(val,kind,h,v);stalled[k2]=0
                    else:stalled[k2]+=1
                else:stalled[k2]+=1
                current=best.get(k2)
                self.trace.append(dict(stage=k2,queries=list(picked) if k2==k else [],stage_total=len(self.stage_trials[k2]),diagnosis_loss=None if current is None else current[0]))
                if current is not None and current[3].max()<=ADEQUATE:
                    self.reasons[k2]="diagnosis_adequate";del need[k2]
                elif stalled[k2]>=3:
                    self.reasons[k2]="no_diagnostic_gain";del need[k2]
                else:need[k2]=max(.01,float(base[k2].mean() if current is None else current[0]))
        # Consume confirmation labels only when a nominated head exists; no refitting.
        self.confirmation_trials=0
        if best:
            q,y=oracle.query(confirm_ids);known[q]=y;self.confirmation_trials=len(confirm_ids)
            v=np.isin(tt,confirm_ids);vy=known[ok][v]
            for k,(_,kind,h,_) in best.items():
                j=STAGES.index(k)
                a=stage_loss(k,vy,s[v,j],tt[v]);b=stage_loss(k,vy,h.score(c[v],s[v,j]),tt[v])
                if acceptable(a,b):
                    self.heads[k]=h;self.enabled[k]=True;self.stage_mode[k]=kind;self.reasons[k]="confirmed"
                else:self.reasons[k]="confirmation_rejected"
        self.labeled=len(oracle.asked);self.diagnosis_trials=len(diag_ids);self.train_trials=sum(map(len,self.stage_trials.values()))
        self.good_trials=len(np.unique(trial[ok&np.isin(trial,list(oracle.asked))]))
        self.valid_segments=int((ok&np.isin(trial,list(oracle.asked))).sum())
        if sum([self.diagnosis_trials,self.confirmation_trials,self.train_trials])!=self.labeled:raise RuntimeError("Budget accounting")
    def score(self,source,day2,shared_scores=None):
        s=(source.score(day2) if shared_scores is None else shared_scores).copy()
        ok=f.usable(day2)
        c=f.aligned(day2,ok)
        for j,k in enumerate(STAGES):
            if self.enabled[k] and ok.any():s[ok,j]=self.heads[k].score(c,s[ok,j])
        return s
    def details(self):
        return dict(trials=self.labeled,good_trials=self.good_trials,segments=self.valid_segments,enabled=self.enabled,
                    diagnosis=self.diagnosis_trials,confirmation=self.confirmation_trials,training=self.train_trials,
                    stage_trials={k:len(v) for k,v in self.stage_trials.items()},fit_trials=self.fit_trials,mode=self.stage_mode,reasons=self.reasons,trace=self.trace)
