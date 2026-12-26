"""Offline cross-task motor evidence and low-band ablation, v6.5."""
import numpy as np
from scipy.special import logsumexp,softmax
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from . import ocular_correction as oc, spatial_ocular as so
from . import typed_ocular_benchmark as old

BINS=tuple(range(6,30,2));N=len(so.MOTOR);D=2*len(BINS)*N
LOW=np.r_[np.arange(N),np.arange(len(BINS)*N,len(BINS)*N+N)]
THRESHOLDS=(.25,.40,.55,.70,.85)
DIRECT=("retain","attenuate","suppress","exclude_denominator","reweight",
        "cognitive_retain","cognitive_attenuate","cognitive_suppress","cognitive_reweight","stable_cognitive")
MODES=("veto","rescue","hybrid")

def features(x,names,fs):
    names=tuple(names)
    if not all(k in names for k in so.MOTOR):raise ValueError("complete motor montage")
    motor=so.eeg_features(x,names,fs)
    a=np.einsum("kc,nct->nkt",so.laplacian(names),x)
    p=np.log(np.maximum(oc.power(a,fs,False).astype(float),1e-12))
    b=np.stack([p[:,1:4].mean(1),p[:,4:].mean(1)],1)
    local=np.c_[b.reshape(len(b),4),b[:,:,0]-b[:,:,1],b.mean(2)]
    # Same scalp channels, independent algorithm and spatial contrasts. The
    # visual region includes physical O1/Oz/O2, not presumed source localization.
    regions=(("Fp1","Fp2","F3","F4","Fz"),("C3","Cz","C4"),("P1","Pz","P2","POz","O1","Oz","O2"))
    ids=[[names.index(k) for k in a] for a in regions]
    v=oc.power(x,fs,False).astype(float);lp=np.log(np.maximum(v,1e-12))
    r=np.stack([lp[:,:,i].mean(2) for i in ids],1)
    topo=np.c_[r.reshape(len(x),-1),r[:,0]-r[:,1],r[:,2]-r[:,1]]
    return dict(motor=motor,local=local,topo=topo)

def subset(r,q):return {k:v[q] for k,v in r.items()}
def combine(rows):
    if not rows:raise ValueError("no rows")
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}

def weights(r,labels):
    """Equal class mass, equal negative task mass, then person and record.
    Different exports with linked identities uncertain conservatively use
    numerical subject blocks; no subject/context identifier as feature."""
    y=np.asarray(labels);w=np.zeros(len(y),float)
    for c in np.unique(y):
        q=y==c;groups=np.unique(r["kind"][q]) if c==0 else ["hand"]
        for kind in groups:
            a=q&(r["kind"]==kind) if c==0 else q
            for p in np.unique(r["person"][a]):
                b=a&(r["person"]==p);recs=np.unique(r["record"][b])
                for rec in recs:
                    z=b&(r["record"]==rec)
                    w[z]=1/(len(groups)*len(np.unique(r["person"][a]))*len(recs)*z.sum())
    return w*len(w)/w.sum()

def matrix(r,mode):
    x=r["motor"].astype(float)
    if mode=="exclude_denominator":
        a=x[:,:12*N].reshape(-1,12,N)
        b=a-logsumexp(a[:,1:],axis=1,keepdims=True)
        x=np.c_[a.reshape(-1,12*N),b.reshape(-1,12*N)]
    if mode=="stable_cognitive":x=np.c_[x,r["local"]]
    if mode=="gate":x=np.c_[r["topo"],r["local"]]
    return x

def stable_effects(r):
    """Fit-only cross-record sign reproducibility and nuisance contrasts.
    Direction and motor-vs-background use whole MI records separately.
    Cognitive-vs-background contrast is pooled by task and source record;
    not assumed to be same person's latent neural activity."""
    x=r["motor"];valid=r["valid"]&np.isfinite(x).all(1)
    q=valid&(r["domain"]=="mi")
    eff=[]
    for rec in np.unique(r["record"][q]):
        mask=q&(r["record"]==rec);parts=[x[mask&(r["y"]==k)] for k in range(3)]
        if min(map(len,parts))<8:continue
        scale=np.maximum(x[mask].std(0),.05)
        eff.append(np.stack([(parts[1].mean(0)+parts[2].mean(0))/2-parts[0].mean(0),parts[1].mean(0)-parts[2].mean(0)])/scale)
    if not eff:raise ValueError("No complete MI training records")
    v=np.stack(eff)
    sign=np.sign(np.median(v,axis=0))
    concord=np.mean(np.sign(v)==sign,axis=0)
    strength=np.median(abs(v),axis=0)*np.clip((concord-.5)*2,0,1)
    motion=np.max(strength,axis=0)
    # A task-reference contrast measures potential nuisance evidence but
    # cannot prove physiology; compare task-balanced per-record means.
    def classmeans(mask):
        return np.stack([x[mask&(r["record"]==k)].mean(0) for k in np.unique(r["record"][mask])])
    ref=classmeans(q&(r["y"]==0));scale=np.maximum(x[q].std(0),.05)
    nuisance={}
    for task in ("ssvep","p300"):
        a=valid&(r["domain"]==task)
        if not a.any():raise ValueError("missing cognitive task "+task)
        nuisance[task]=abs(np.median(classmeans(a),0)-np.median(ref,0))/scale
    noise=np.maximum(nuisance["ssvep"],nuisance["p300"])
    ratio=motion/(motion+noise+.05)
    w=np.ones(D);w[LOW]=np.clip(.15+.85*ratio[LOW],.15,1.)
    shared=np.clip(.25+.75*np.max(concord,axis=0),.25,1.)
    shared[LOW]*=w[LOW]
    return w,shared,dict(record_count=len(v),low_weights=w[LOW].tolist(),direction_sign_agreement=float(concord[1].mean()),
        motion_sign_agreement=float(concord[0].mean()),low_motion_strength=motion[LOW].tolist(),
        low_nuisance={k:a[LOW].tolist() for k,a in nuisance.items()},
        motion_sign=sign[0].tolist(),direction_sign=sign[1].tolist(),stable_weight=shared.tolist())

class Head:
    def __init__(self,mode,weight):
        self.mode=mode;self.weight=np.asarray(weight,float)
    def fit(self,r,labels=None,negative_multiplier=1.):
        x=matrix(r,self.mode);q=r["valid"]&np.isfinite(x).all(1)
        z=subset(r,q);y=z["y"] if labels is None else np.asarray(labels)[q]
        if not np.array_equal(np.unique(y),np.arange(len(np.unique(y)))) or len(np.unique(y))<2:raise ValueError("classes")
        w=weights(z,y)
        if negative_multiplier!=1.:
            if not np.isfinite(negative_multiplier) or negative_multiplier<=0:raise ValueError("negative class multiplier")
            w=np.where(y==0,w*negative_multiplier,w);w*=len(w)/w.sum()
        self.scale=StandardScaler().fit(x[q],sample_weight=w)
        self.clf=LogisticRegression(C=.1,max_iter=600,random_state=0).fit(self.scale.transform(x[q])*self.weight,y,sample_weight=w)
        return self
    def predict(self,r):
        x=matrix(r,self.mode);q=r["valid"]&np.isfinite(x).all(1)
        p=np.full((len(x),len(self.clf.classes_)),np.nan)
        if q.any():p[q]=self.clf.predict_proba(self.scale.transform(x[q])*self.weight)
        return p
    def coefficients(self):
        return dict(weight=self.weight.tolist(),mean=self.scale.mean_.tolist(),scale=self.scale.scale_.tolist(),
                    coefficients=self.clf.coef_.tolist(),intercept=self.clf.intercept_.tolist())

class Study:
    def fit(self,r):
        if not set(np.unique(r["domain"]))=={"mi","ssvep","p300"}:raise ValueError("requires all three paradigms")
        w,stable,self.evidence=stable_effects(r)
        mi=subset(r,r["domain"]=="mi")
        full=np.ones(D);attenuate=full.copy();attenuate[LOW]=.25;suppress=full.copy();suppress[LOW]=0
        plan={"retain":(mi,full),"attenuate":(mi,attenuate),"suppress":(mi,suppress),
              "exclude_denominator":(mi,suppress),"reweight":(mi,w),"cognitive_retain":(r,full),
              "cognitive_attenuate":(r,attenuate),"cognitive_suppress":(r,suppress),
              "cognitive_reweight":(r,w),"stable_cognitive":(r,np.r_[stable,np.ones(r["local"].shape[1])])}
        self.heads={k:Head(k,a).fit(z) for k,(z,a) in plan.items()}
        # Separate motion/nonmotion classifier with frontal, central, occipital
        # contrasts and local rhythms. Trained on real task labels, no EOG or IDs.
        g=np.ones(r["topo"].shape[1]+r["local"].shape[1]);self.gate=Head("gate",g).fit(r,(r["y"]>0).astype(int))
        return self
    def score(self,r):
        scores={k:h.predict(r) for k,h in self.heads.items()};g=self.gate.predict(r)[:,1]
        return scores,g
    def metadata(self):
        return dict(evidence=self.evidence,heads={k:h.coefficients() for k,h in self.heads.items()},gate=self.gate.coefficients())

def policy(raw,alt,stable,gate,threshold,mode):
    """Veto/rescue use only scores. Ambiguous witness -> raw, no flips.
    Invalid rows stay invalid. No labels or target adaptation."""
    if mode not in MODES or not 0<=threshold<=1:raise ValueError("policy")
    a,b,c=[old.commands(p) for p in (raw,alt,stable)]
    q=np.isfinite(raw).all(1)&np.isfinite(gate)
    z=raw.copy()
    if mode in ("veto","hybrid"):
        reject=q&(a>0)&(gate<threshold)
        z[reject]=[1.,0.,0.]
    if mode in ("rescue","hybrid"):
        use=q&(a==0)&(b>0)&(b==c)&(gate>=threshold)
        z[use]=alt[use]
    return z

def all_policies(scores,g):
    z=dict(scores)
    for mode in MODES:
        for t in THRESHOLDS:
            z[f"{mode}:{t:.2f}"]=policy(scores["retain"],scores["cognitive_reweight"],scores["stable_cognitive"],g,t,mode)
    return z

def trials(r,s):
    out={}
    q=r["valid"]&(r["y"]>0)&np.isfinite(s).all(1)
    for record in np.unique(r["record"][q]):
        for tr in np.unique(r["trial"][(r["record"]==record)&q]):
            a=(r["record"]==record)&(r["trial"]==tr)&q
            if a.sum()!=4 or len(set(r["y"][a]))!=1:continue
            out[(str(record),int(tr))]=(int(r["y"][a][0]),int(old.commands(s[a].mean(0,keepdims=True))[0]))
    return out

def statistics(r,s):
    p=old.commands(s);q=r["valid"];y=r["y"];tr=trials(r,s)
    result=dict(windows=int(q.sum()),hand=[int((q&(y==k)).sum()) for k in (1,2)],
        correct=[int((q&(y==k)&(p==k)).sum()) for k in (1,2)],
        wrong=[int((q&(y==k)&(p>0)&(p!=k)).sum()) for k in (1,2)],
        trial_eligible=[sum(a==k for a,b in tr.values()) for k in (1,2)],
        trial_correct=[sum(a==k and b==k for a,b in tr.values()) for k in (1,2)],
        trial_wrong=[sum(a==k and b not in (0,k) for a,b in tr.values()) for k in (1,2)])
    result["negative"]={str(k):dict(n=int((q&(y==0)&(r["kind"]==k)).sum()),
            false=int((q&(y==0)&(r["kind"]==k)&(p>0)).sum()))
        for k in np.unique(r["kind"][y==0])}
    return result

def compare(r,raw,cand):
    a,b=old.commands(raw),old.commands(cand);q=r["valid"];y=r["y"]
    m,n=statistics(r,raw),statistics(r,cand)
    neg=q&(y==0);wrong=q&(y>0)&(b>0)&(b!=y)&(b!=a)
    new_false=int((neg&(b>0)&(b!=a)).sum())
    oldtr,newtr=trials(r,raw),trials(r,cand)
    newwrong=sum(c not in (0,k) and (j not in oldtr or oldtr[j][1]!=c) for j,(k,c) in newtr.items())
    gain=sum(n["correct"])-sum(m["correct"]);tgain=sum(n["trial_correct"])-sum(m["trial_correct"])
    fdelta=sum(a["false"] for a in m["negative"].values())-sum(a["false"] for a in n["negative"].values())
    class_ok=all(x>=a for field in ("correct","trial_correct") for x,a in zip(n[field],m[field]))
    # Each record's hand classes must also avoid trial recall loss and new risky
    # windows/trials are vetoed individually; no exchange of error locations.
    record_ok=True
    for rec in np.unique(r["record"][q&(y>0)]):
        for k in (1,2):
            before=sum(j[0]==rec and c==k and p==k for j,(c,p) in oldtr.items())
            after=sum(j[0]==rec and c==k and p==k for j,(c,p) in newtr.items())
            if after<before:record_ok=False
    ok=bool(class_ok and record_ok and not new_false and not wrong.any() and not newwrong and (gain>0 or tgain>0 or fdelta>0))
    return dict(metrics=n,new_false=new_false,new_wrong_windows=int(wrong.sum()),new_wrong_trials=int(newwrong),
                correct_gain=gain,trial_gain=tgain,false_reduction=fdelta,class_ok=class_ok,record_trial_ok=record_ok,pass_risk=ok)

def freeze(t,ts,c,cs):
    """Select exactly once using tune; same proposal accepted only by check."""
    a={k:compare(t,ts["retain"],p) for k,p in ts.items()}
    good=[k for k,v in a.items() if k!="retain" and v["pass_risk"]]
    proposed=max(good,key=lambda k:(a[k]["trial_gain"],a[k]["correct_gain"],a[k]["false_reduction"])) if good else "retain"
    b={k:compare(c,cs["retain"],p) for k,p in cs.items()}
    chosen=proposed if proposed!="retain" and b[proposed]["pass_risk"] else "retain"
    return chosen,dict(proposed=proposed,chosen=chosen,tune=a,check=b)

def attribution(r,head,score):
    """Exact raw model logit attribution and direct standardized 6–8 Hz
    counterfactual (not retraining or physical signal removal)."""
    p=old.commands(score);valid=r["valid"];q=valid&(p>0)
    idx=np.flatnonzero(q);x=matrix(r,head.mode)[idx]
    z=head.scale.transform(x)*head.weight if len(idx) else np.empty((0,len(head.weight)))
    coeff=head.clf.coef_[p[idx]]-head.clf.coef_[0]
    terms=z*coeff;bias=head.clf.intercept_[p[idx]]-head.clf.intercept_[0]
    logits=head.clf.decision_function(z) if len(idx) else np.empty((0,3))
    expected=logits[np.arange(len(idx)),p[idx]]-logits[:,0]
    err=float(np.max(abs(terms.sum(1)+bias-expected),initial=0.))
    if err>1e-8:raise ValueError("logit attribution mismatch")
    # Set direct standardized low-band feature values to their training means;
    # remaining relative features can still encode low-frequency denominator.
    zero=z.copy();zero[:,LOW]=0
    direct=old.commands(softmax(head.clf.decision_function(zero),axis=1)) if len(idx) else np.empty(0,int)
    vals=terms[:,:D].reshape(len(idx),2,12,N)
    out={}
    for task in np.unique(r["kind"]):
        mask=r["kind"][idx]==task;false=mask&(r["y"][idx]==0);true=mask&(r["y"][idx]==p[idx])
        def summarise(a):
            return dict(n=int(a.sum()),low_net=float(vals[a,:,0].sum()),all_feature_net=float(vals[a].sum()),
                bias_net=float(bias[a].sum()),band_net={str(k):float(vals[a,:,i].sum()) for i,k in enumerate(BINS)},
                low_abs_mean=float(np.mean(np.sum(vals[a,:,0],axis=(1,2)))) if a.any() else None,
                direct_abstain=int((a&(direct==0)).sum()),direct_changed=int((a&(direct!=p[idx])).sum()))
        out[str(task)]=dict(false=summarise(false),correct=summarise(true))
    # Within-record EOG RMS association only; not a causal source estimate.
    corr=[]
    for rec in np.unique(r["record"][valid]):
        a=valid&(r["record"]==rec)&np.isfinite(r["eog_rms"])
        x=r["motor"][a][:,LOW[:N]].mean(1);e=np.log(np.maximum(r["eog_rms"][a],.01))
        if len(x)>5 and x.std()>1e-9 and e.std()>1e-9:
            corr.append(dict(record=str(rec),domain=str(r["domain"][a][0]),correlation=float(np.corrcoef(x,e)[0,1])))
    return dict(tasks=out,max_logit_error=err,eog_proxy_correlation=corr)
