"""Offline cue-decoupled motor decoding with a validation-only risk gate.

The feature residual is a conditional association, not a causal identification
or a proof of online device safety. No device I/O is implemented.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

HAND = (1,2)
RISK = dict(negative_trial=.05,negative_frame=.03,negative_episodes_per_hour=36.,wrong_any=.05)
# All thresholds frozen before independent outcome evaluation.
BASE_GRID=(.55,.65,.75,.85,.90,.95,.98,1.01)
DIRECTION_GRID=(.55,.65,.75,.85,.95,1.01)
WITNESS_GRID=(.50,.65,.80,.90,1.01)
RECOVERY_GRID=(.65,.80,.90,.95,.98,1.01)
PERSIST=2

def profile(x,ok,y):
    q=ok&np.isin(y,[0,4,5,6,7,8,10])
    if q.sum()<40:return None
    med=np.median(x[q],axis=0)
    mad=np.median(np.abs(x[q]-med),axis=0)*1.4826
    return med,np.maximum(mad,.25)

def normalize(x,p):
    return np.clip((x-p[0])/p[1],-8,8)

def controls(x):
    # Frontal/posterior plus central theta; not a pure measurement of attention.
    return np.concatenate([x[:,[0,1,2,6,7,8],:].reshape(len(x),-1),
                           x[:,[3,4,5],0]],axis=1)

def physiology(x):
    c=x[:,[3,4,5,9,10],1:]
    # Central-relative and focal left-right contrasts; mu + two beta bands.
    spatial=np.stack([x[:,3,1:]-(x[:,0,1:]+x[:,6,1:])/2,
                      x[:,5,1:]-(x[:,2,1:]+x[:,8,1:])/2,
                      x[:,3,1:]-x[:,5,1:],x[:,9,1:]-x[:,10,1:]],axis=1)
    return np.concatenate([c.reshape(len(x),-1),spatial.reshape(len(x),-1)],axis=1)

def side_features(x):
    return np.concatenate([x[:,[3,5,9,10],1:].reshape(len(x),-1),
        x[:,3,1:]-x[:,5,1:],x[:,9,1:]-x[:,10,1:]],axis=1)

def weights(y,groups):
    """Each subject x state receives equal mass within its state.
    Every positive/negative state receives equal total weight."""
    y=np.asarray(y);groups=np.asarray(groups);w=np.zeros(len(y))
    for c in np.unique(y):
        q=y==c;g=np.unique(groups[q])
        for p in g:
            i=q&(groups==p);w[i]=1/(len(g)*i.sum())
    return w*len(w)/w.sum()

def classifier(x,y,w):
    if len(np.unique(y))!=2:raise ValueError("Missing binary class")
    # Rebalance binary label after state/domain balancing, not by sample count.
    w=np.asarray(w,dtype=float).copy()
    for v in (False,True):w[y==v]/=w[y==v].sum()
    w*=len(w)/w.sum()
    return LogisticRegression(C=.2,max_iter=500,random_state=45).fit(x,y,sample_weight=w)

def proba(model,x):return model.predict_proba(x)[:,1]

def sample(rows,baseline=False,pre=False,cap=1200):
    xs=[];ys=[];gs=[];ks=[]
    for r in rows:
        if baseline and r["task"]!="HaLT":continue
        sel=r["ok"]&(r["pre"]==pre)
        for c in np.unique(r["y"][sel]):
            i=np.flatnonzero(sel&(r["y"]==c))
            # Fixed stride within every state / subject / task, not confident-only.
            i=i[np.linspace(0,len(i)-1,min(cap,len(i))).astype(int)]
            xs.append(r["x"][i]);ys.append(r["y"][i]);gs.extend([r["person"]]*len(i));ks.append(r["cue"][i])
    if not xs:raise ValueError("No usable fit samples")
    return np.concatenate(xs),np.concatenate(ys),np.array(gs),np.concatenate(ks)

class Baseline:
    """v4.4-style decoupled shared+local full bandpower and direction heads,
    re-trained for the shorter common-montage protocol (not old frozen weights)."""
    def __init__(self,x,y,g):
        w=weights(y,g);q=np.isin(y,HAND)
        self.motion=classifier(x.reshape(len(x),-1),q,w)
        self.direction=classifier(side_features(x[q]),y[q]==2,w[q])
    def score(self,x):
        return proba(self.motion,x.reshape(len(x),-1)),proba(self.direction,side_features(x))

class Witness:
    def __init__(self,x,y,g,cue,hard):
        w=weights(y,g)
        neg=~np.isin(y,HAND)
        # Learned only on non-target states; cognitive electrical activity can
        # correlate with motor physiology, so keep original focal evidence too.
        self.nuisance=Ridge(alpha=30.).fit(controls(x[neg]),physiology(x[neg]),sample_weight=w[neg])
        v=self.features(x)
        # Upweight confident out-of-subject baseline positives on negatives.
        # Balance cue-matched left/right visual and imagery states separately.
        # No cue identity is supplied to any classifier at prediction time.
        h=w*(1+3*hard*neg)
        for side,passive in ((1,4),(2,5)):
            a=(y==side);b=(y==passive)
            if not a.any() or not b.any():raise ValueError("Missing matched visual control")
            # Give equal total contribution to imagery and same-cue visual control.
            h[b]*=h[a].sum()/h[b].sum()
        self.motor=classifier(v,np.isin(y,HAND),h)
        self.right=classifier(v,y==2,h)
        self.left=classifier(v,y==1,h)
        q=np.isin(y,HAND)
        self.direction=classifier(side_features(x[q]),y[q]==2,w[q])
        self.control_only=classifier(controls(x),np.isin(y,HAND),w)
    def features(self,x):
        p=physiology(x)
        return np.concatenate([p,p-self.nuisance.predict(controls(x))],axis=1)
    def score(self,x):
        v=self.features(x)
        return dict(witness=proba(self.motor,v),right=proba(self.right,v),
                    left=proba(self.left,v),side=proba(self.direction,side_features(x)),
                    control=proba(self.control_only,controls(x)))

def fit(rows):
    x,y,g,_=sample(rows,baseline=True)
    b=Baseline(x,y,g)
    u,v,p,c=sample(rows)
    hard=np.zeros(len(v))
    for group in np.unique(p):
        q=p==group;t=g!=group
        # A Kaya subject is completely withheld from its OOF model;
        # sit groups are all unseen by the Kaya-only baseline.
        m=Baseline(x[t],y[t],g[t]) if (g==group).any() else b
        hard[q]=m.score(u[q])[0]
    return b,Witness(u,v,p,c,hard)

def scores(rows,b,w):
    out=[]
    for p in sorted({r["person"] for r in rows}):
        rr=[r for r in rows if r["person"]==p]; local=None
        if any(r["task"]=="HaLT" and r["ok"].any() for r in rr):
            try:
                x,y,g,_=sample(rr,baseline=True,pre=True)
                if all((y==c).sum()>=8 for c in (0,1,2)):local=Baseline(x,y,g)
            except ValueError:pass
        for r in rr:
            q=~r["pre"];ok=r["ok"][q];x=r["x"][q];n=len(x)
            keys=("motion","direction","witness","right","left","side","control")
            a={k:np.full(n,np.nan) for k in keys}
            if ok.any():
                m,d=b.score(x[ok])
                if local is not None:
                    lm,ld=local.score(x[ok]);m=.6*m+.4*lm;d=.6*d+.4*ld
                v=w.score(x[ok])
                for k,z in dict(v,motion=m,direction=d).items():a[k][ok]=z
            out.append(dict(a,person=p,task=r["task"],y=r["y"][q],cue=r["cue"][q],
                            trial=r["trial"][q],tick=r["tick"][q],ok=ok,local=local is not None))
    return out

def persist(cmd,tick):
    """Emit only after two same-side adjacent causal windows. Never bridge gaps."""
    cmd=np.asarray(cmd)
    if len(cmd)!=len(tick):raise ValueError("Timeline mismatch")
    out=np.zeros_like(cmd)
    if len(cmd)>1:
        q=(cmd[1:]>0)&(cmd[1:]==cmd[:-1])&(np.diff(tick)==1)
        out[1:]=np.where(q,cmd[1:],0)
    return out

def baseline_commands(r,mt,dt):
    q=r["ok"]&np.isfinite(r["motion"])&np.isfinite(r["direction"])&(r["motion"]>=mt)
    raw=np.where(q&(r["direction"]>=dt),2,np.where(q&(r["direction"]<=1-dt),1,0))
    return persist(raw,r["tick"])

def protected_commands(r,base,vt,rt=1.01,st=.75,mt=.5):
    good=r["ok"]&np.isfinite(r["witness"])&np.isfinite(r["side"])
    agrees=((base==1)&(r["side"]<=.5)&(r["left"]>=.5))|((base==2)&(r["side"]>=.5)&(r["right"]>=.5))
    keep=good&agrees&(r["witness"]>=vt)
    # Only a previously abstained right-hand candidate may be added; a
    # previously accepted direction can never be replaced with another.
    raw=np.where(good&(r["motion"]>=mt)&(r["witness"]>=vt)&(r["right"]>=rt)&(r["side"]>=st)&(r["direction"]>=.5),2,0)
    recover=persist(raw,r["tick"])==2
    return np.where(keep,base,np.where((base==0)&recover,2,0))

class Audit:
    """Trial/active-frame/episode risk. Scores only the declared labeled exposure."""
    def __init__(self,rows):
        self.rows=rows
        self.classes=sorted({int(c) for r in rows for c in np.unique(r["y"])})
        self.parts=[]
        for r in rows:
            y=r["y"];t=r["trial"];tick=r["tick"]
            # A trial belongs to exactly one class. No cross-record joins.
            _,ids=np.unique(np.stack([y,t],1),axis=0,return_inverse=True)
            n=int(ids.max())+1 if len(ids) else 0
            ix={}
            for c in self.classes:
                i=np.flatnonzero(y==c)
                if len(i):ix[c]=(i,np.unique(ids[i]),int(np.unique(ids[i]).size))
            adjacent=np.r_[False,np.diff(tick)==1] if len(tick) else np.zeros(0,bool)
            self.parts.append((ids,n,ix,adjacent))
    def metric(self,commands):
        out={str(c):dict(trials=0,frames=0,hit=0,active=0,episodes=0,wrong_any=0,wrong_frames=0,correct=0,false_left=0,false_right=0,left_frames=0,right_frames=0) for c in self.classes}
        for r,cmd,(ids,n,ix,adjacent) in zip(self.rows,commands,self.parts):
            positive=cmd>0
            trial_hit=np.bincount(ids,weights=positive,minlength=n)>0
            left=np.bincount(ids,weights=cmd==1,minlength=n)>0
            right=np.bincount(ids,weights=cmd==2,minlength=n)>0
            # Count each new direction as an episode. Label transitions are
            # counted conservatively as new class-specific episodes.
            starts=positive&(~adjacent|np.r_[True,(cmd[1:]!=cmd[:-1])|(r["y"][1:]!=r["y"][:-1])])
            for c,(i,j,nt) in ix.items():
                a=out[str(c)];a["trials"]+=nt;a["frames"]+=len(i)
                a["hit"]+=int(trial_hit[j].sum());a["active"]+=int(positive[i].sum());a["episodes"]+=int(starts[i].sum())
                a["left_frames"]+=int((cmd[i]==1).sum());a["right_frames"]+=int((cmd[i]==2).sum())
                if c in HAND:
                    corr,wrong=(left,right) if c==1 else (right,left)
                    a["wrong_any"]+=int(wrong[j].sum());a["correct"]+=int((corr[j]&~wrong[j]).sum())
                    a["wrong_frames"]+=int((cmd[i]==3-c).sum())
                else:
                    a["false_left"]+=int(left[j].sum());a["false_right"]+=int(right[j].sum())
        for a in out.values():
            a["hours"]=a["frames"]*.1/3600
            a["episodes_per_hour"]=a["episodes"]/a["hours"] if a["hours"] else 0.
        return out

def passes(m):
    return all((v["wrong_any"]<=RISK["wrong_any"]*v["trials"]+1e-9 if int(k) in HAND else
        v["hit"]<=RISK["negative_trial"]*v["trials"]+1e-9 and
        v["active"]<=RISK["negative_frame"]*v["frames"]+1e-9 and v["episodes_per_hour"]<=RISK["negative_episodes_per_hour"]+1e-9)
        for k,v in m.items())

def compare(base,new):
    diff={}
    if base.keys()!=new.keys():raise ValueError("Risk class mismatch")
    for k,b in base.items():
        for f in (("wrong_any","wrong_frames") if int(k) in HAND else
                  ("hit","active","episodes","false_left","false_right","left_frames","right_frames")):
            diff[f"{k}:{f}"]=new[k][f]-b[f]
    return {"no_increase":all(v<=0 for v in diff.values()),"delta":diff}

def totals(m):
    return dict(left_correct=m.get("1",{}).get("correct",0),right_correct=m.get("2",{}).get("correct",0),
                correct=sum(v["correct"] for v in m.values()),wrong=sum(v["wrong_any"] for v in m.values()),
                false_trials=sum(v["hit"] for k,v in m.items() if int(k) not in HAND),
                false_episodes=sum(v["episodes"] for k,v in m.items() if int(k) not in HAND))

def rank(m):
    v=totals(m);return (v["correct"],v["right_correct"],-v["wrong"],-v["false_trials"],-v["false_episodes"])

def calibrate(rows):
    audit=Audit(rows);best=None
    for mt in BASE_GRID:
        for dt in DIRECTION_GRID:
            p=[baseline_commands(r,mt,dt) for r in rows];m=audit.metric(p)
            if passes(m):
                key=rank(m)+(mt+dt,)
                if best is None or key>best[0]:best=key,dict(mt=mt,dt=dt,metrics=m),p
    _,base,p=best
    veto=None;recovery=None
    for vt in WITNESS_GRID:
        for rt in RECOVERY_GRID:
            for st in ((.65,.8) if rt<=1 else (.8,)):
                c=[protected_commands(r,z,vt,rt,st) for r,z in zip(rows,p)];m=audit.metric(c)
                if not passes(m) or not compare(base["metrics"],m)["no_increase"]:continue
                # Prioritize useful right recovery only after all risk checks.
                key=rank(m)+(vt+rt+st,)
                entry=key,dict(vt=vt,rt=rt,st=st,metrics=m)
                if rt>1 and (veto is None or key>veto[0]):veto=entry
                if recovery is None or key>recovery[0]:recovery=entry
    return dict(baseline=base,veto=veto[1],recovery=recovery[1])

def matched_auc(rows):
    out={}
    for person in sorted({r["person"] for r in rows}):
        rr=[r for r in rows if r["person"]==person];v={}
        for c,n in ((1,4),(2,5)):
            for k in ("motion","witness","control","right" if c==2 else "left"):
                label=[];value=[]
                for r in rr:
                    q=np.isin(r["y"],[c,n])&np.isfinite(r[k])
                    for t in np.unique(r["trial"][q]):
                        i=q&(r["trial"]==t);label.append(int(r["y"][i][0]==c));value.append(float(np.mean(r[k][i])))
                if len(set(label))==2:v[f"{c}:{k}"]=float(roc_auc_score(label,value))
        if v:out[person]=v
    return out
