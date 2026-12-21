"""Independent activity proxy + active-only causal motor decoder (v1.8).

Research classification only, not verified intent or a command controller.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .temporal_transformer import (CONTEXT,WIDTH,LAYERS,HEADS,BATCH,EPOCHS,
    context_indices,pack_source,CausalTemporalTransformer,TemporalEncoder,_gather,_INIT_LOCK)

MOTOR_WEIGHTS=(0.,.25,.5,.75,1.)
ACTIVITY_GRID=(.50,.60,.70,.75,.80,.85,.90,.93,.95,.97,.99)
CLASS_GRID=(.30,.40,.50,.60,.70,.80,.90)
SHIFT_GRID=(0.,.05,.10)
IDLE_BUDGET=.05
REST_BUDGET=.005
MIN_GROUP=10


def activity_features(z,valid):
    """Independent raw descriptor + causal spectral mean/change.

    No cue boundaries are needed at inference. Invalid windows reset context.
    All features use only completed windows.
    """
    x=np.asarray(z,dtype=np.float32);ok=np.asarray(valid)
    if x.ndim!=2 or x.shape[1]<90 or ok.ndim!=1 or ok.dtype!=bool or len(x)!=ok.sum() or not np.isfinite(x).all():
        raise ValueError("Invalid activity stream.")
    ix=context_indices(ok);m=ix>=0
    spec=x[:,-90:];prev=spec[np.maximum(ix,0)]*m[...,None]
    mean=prev.sum(1)/m.sum(1,keepdims=True)
    return np.concatenate([x,mean,spec-mean],axis=1).astype(np.float32)


def _balanced(y,total):
    y=np.asarray(y);classes,inv,cnt=np.unique(y,return_inverse=True,return_counts=True)
    return total/(len(classes)*cnt[inv])


@dataclass(frozen=True)
class LinearHead:
    scaler: StandardScaler
    model: LogisticRegression
    def predict(self,x):
        return self.model.predict_proba(np.clip(self.scaler.transform(x),-8,8))


def fit_activity(sx,sy,tx,ty,rest):
    """Binary head trained independently from motor classes or motor scores.

    Task source 50%, target 40%, external rest 10% weight, class-balanced
    within task groups. Source-only scaling. Rest is a background proxy.
    """
    sy=(np.asarray(sy)>0).astype(int);ty=(np.asarray(ty)>0).astype(int)
    if set(sy)!={0,1} or set(ty)!={0,1} or len(rest)==0:raise ValueError("Need both task states and rest training.")
    sc=StandardScaler().fit(sx)
    x=np.concatenate([sx,tx,rest]);y=np.concatenate([sy,ty,np.zeros(len(rest),int)])
    n=len(x);w=np.concatenate([_balanced(sy,n*.50),_balanced(ty,n*.40),np.full(len(rest),n*.10/len(rest))])
    model=LogisticRegression(C=.015,max_iter=400,random_state=180)
    model.fit(np.clip(sc.transform(x),-8,8),y,sample_weight=w)
    return LinearHead(sc,model)


def fit_motor_encoder(streams,*,seed=180,epochs=EPOCHS):
    """Source-only causal Transformer, loss restricted to four active labels."""
    z,ix,y=pack_source(streams)
    take=y>0;ix=ix[take];y=y[take]
    if set(y)!={1,2,3,4} or epochs<1:raise ValueError("Need four source motor classes.")
    sc=StandardScaler().fit(z[ix[:,-1]])
    x=np.clip(sc.transform(z),-8,8).astype(np.float32)
    with _INIT_LOCK:
        torch.manual_seed(seed);net=CausalTemporalTransformer(z.shape[1])
        net.head=nn.Linear(WIDTH,4)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    w=torch.tensor(len(y)/(4*np.bincount(y-1,minlength=4)),dtype=torch.float32)
    rng=np.random.default_rng(seed);loss_fn=nn.CrossEntropyLoss(weight=w)
    net.train()
    for _ in range(epochs):
        order=rng.permutation(len(y))
        for off in range(0,len(order),BATCH):
            sel=order[off:off+BATCH];xx=torch.from_numpy(_gather(x,ix[sel]))
            yy=torch.from_numpy((y[sel]-1).astype(np.int64));opt.zero_grad(set_to_none=True)
            logits,_=net(xx);loss=loss_fn(logits,yy);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    net.eval();hs=[]
    with torch.inference_mode():
        for off in range(0,len(ix),BATCH):
            _,h=net(torch.from_numpy(_gather(x,ix[off:off+BATCH])));hs.append(h.numpy())
    return TemporalEncoder(sc,net),np.concatenate([np.concatenate(hs),z[ix[:,-1],-90:]],axis=1),y


def motor_features(encoder,z,valid):
    p,h=encoder.encode(z,valid)
    if p.shape[1]!=4:raise ValueError("Expected active-only encoder.")
    return np.concatenate([h,np.asarray(z)[:,-90:]],axis=1)


def fit_motor_heads(sx,sy,tx,ty):
    """Separate four-class pooled and target-only heads; no idle training labels."""
    sy=np.asarray(sy);ty=np.asarray(ty)
    if set(sy)!={1,2,3,4} or set(ty)!={1,2,3,4}:raise ValueError("Need all four active classes.")
    sc=StandardScaler().fit(sx);n=len(sx)+len(tx)
    x=np.clip(sc.transform(np.concatenate([sx,tx])),-8,8)
    y=np.concatenate([sy,ty]);w=np.concatenate([_balanced(sy,n*.75),_balanced(ty,n*.25)])
    pooled=LogisticRegression(C=.02,max_iter=400,random_state=181).fit(x,y,sample_weight=w)
    local=LogisticRegression(C=.02,max_iter=400,random_state=182).fit(
        np.clip(sc.transform(tx),-8,8),ty,sample_weight=_balanced(ty,len(ty)))
    return LinearHead(sc,pooled),LinearHead(sc,local)


def checked_motor(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=2 or p.shape[1]!=4 or not len(p) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1.,atol=1e-5):
        raise ValueError("Expected normalized four-class scores.")
    return p


def choose_motor_weight(y,pooled,local):
    y=np.asarray(y);p=checked_motor(pooled);q=checked_motor(local)
    if set(y)!={1,2,3,4} or p.shape!=q.shape or len(y)!=len(p):raise ValueError("Invalid calibration.")
    def ba(w):
        pred=((1-w)*p+w*q).argmax(1)+1
        return np.mean([(pred[y==c]==c).mean() for c in (1,2,3,4)])
    return max(MOTOR_WEIGHTS,key=lambda w:(ba(w),-w))


def motor_temperature(y,p):
    y=np.asarray(y);p=checked_motor(p)
    if len(y)!=len(p) or not np.isin(y,(1,2,3,4)).all():raise ValueError("Invalid motor labels.")
    def nll(t):
        q=temperature4(p,t)
        return -np.log(np.clip(q[np.arange(len(y)),y-1],1e-9,1)).mean()
    return min((.5,.75,1.,1.25,1.5,2.,3.,4.),key=nll)


def temperature4(p,t):
    p=checked_motor(p)
    if not .5<=t<=4.:raise ValueError("Invalid temperature.")
    return softmax(np.log(np.clip(p,1e-9,1))/t,axis=1)


def forced_states(a,q):
    q=checked_motor(q);a=np.asarray(a,dtype=float)
    if a.shape!=(len(q),) or not np.isfinite(a).all() or ((a<0)|(a>1)).any():raise ValueError("Invalid activity score.")
    return np.where(a>=.5,q.argmax(1)+1,0)


def confirm_candidates(candidate,dwell):
    """Confirm same positive class in consecutive completed windows.

    Rejected/inactive/invalid windows reset the sequence. Return per-window
    decisions, not command events. Input must represent a full timeline.
    """
    p=np.asarray(candidate)
    if p.ndim!=1 or not np.isin(p,(-1,0,1,2,3,4)).all() or dwell not in (1,2,3):
        raise ValueError("Invalid confirmation inputs.")
    out=p.copy();active=p>0;match=active.copy()
    for lag in range(1,dwell):
        same=np.zeros(len(p),bool)
        if lag<len(p):same[lag:]=p[lag:]==p[:-lag]
        match&=same
    out[active&~match]=-1
    return out


def candidate_states(a,q,strata,policy):
    q=checked_motor(q);a=np.asarray(a,dtype=float);s=np.asarray(strata)
    if a.shape!=(len(q),) or s.shape!=a.shape or not np.isfinite(a).all() or ((a<0)|(a>1)).any() or not np.isin(s,(-1,0,1)).all():
        raise ValueError("Invalid gate input.")
    out=np.full(len(a),-1,int)
    if not policy["enabled"]:return out
    am=float(policy["activity"]);cm=float(policy["class_conf"]);delta=float(policy["shift_margin"])
    if not .5<=am<=1 or not .25<=cm<=1 or not 0<=delta<=.2:raise ValueError("Invalid policy threshold.")
    allow=(s==0)|((s==1)&policy["shift_enabled"])
    at=np.minimum(am+delta*(s==1),.999);ct=np.minimum(cm+delta*(s==1),.999)
    # A distinct idle decision only when the activity score supports it.
    out[allow&(a<=1-at)]=0
    motor=allow&(a>=at)&(q.max(1)>=ct)
    out[motor]=q.argmax(1)[motor]+1
    return out


def decode_timeline(a,q,strata,valid,policy):
    ok=np.asarray(valid)
    if ok.ndim!=1 or ok.dtype!=bool or ok.sum()!=len(a):raise ValueError("Timeline mismatch.")
    p=np.full(len(ok),-1,int);p[ok]=candidate_states(a,q,strata,policy)
    return confirm_candidates(p,int(policy["dwell"]))


def _pack_calibration(streams):
    """Concatenate full timelines with invalid sentinel between recordings."""
    aa=[];qq=[];ss=[];valid=[];yy=[];groups=[]
    for r in streams:
        ok=np.asarray(r["ok"],bool);y=np.asarray(r["truth"]);a=np.asarray(r["a"])
        if len(y)!=len(ok) or ok.sum()!=len(a):raise ValueError("Calibration timeline mismatch.")
        aa.append(a);qq.append(r["q"]);ss.append(r["strata"])
        valid.append(np.r_[ok,False]);yy.append(np.r_[y,-1])
        groups.append(np.r_[np.full(len(ok),r["group"],int),-1])
    return np.concatenate(aa),np.concatenate(qq),np.concatenate(ss),np.concatenate(valid),np.concatenate(yy),np.concatenate(groups)


def choose_dual_policy(streams,*,dwells=(1,),min_group=MIN_GROUP):
    """T trial-held-out and distinct rest-validation policy grid.

    Require worst supported clean/noisy idle <=5%, rest eye group <=0.5%;
    also constrain sufficient normal/shift subgroup counts. Choose max
    worst-condition correct active recall; disabled output is fallback.
    """
    a,q,s,ok,y,g=_pack_calibration(streams)
    q=checked_motor(q)
    # g=0 clean task, 1 noisy task, 2 open rest, 3 closed rest.
    # All masks have full chronology; sparse strata do not create fake support.
    sf=np.full(len(ok),-2,int);sf[ok]=s
    idle=[ok&(g==k)&(y==0) for k in (0,1)]
    active=[ok&(g==k)&(y>0) for k in (0,1)]
    rest=[ok&(g==k) for k in (2,3)]
    if any(not m.any() for m in idle+active+rest):raise ValueError("Missing calibration group.")
    shift_enabled=all(int((m&(sf==1)).sum())>=min_group for m in [
        idle[0]|idle[1],active[0]|active[1],rest[0]|rest[1]])
    idle_masks=idle+[m&(sf==k) for m in idle for k in (0,1) if int((m&(sf==k)).sum())>=min_group]
    rest_masks=rest+[m&(sf==k) for m in rest for k in (0,1) if int((m&(sf==k)).sum())>=min_group]
    best=None
    for at in ACTIVITY_GRID:
        for ct in CLASS_GRID:
            for delta in SHIFT_GRID:
                for dw in dwells:
                    pol=dict(enabled=True,activity=at,class_conf=ct,shift_margin=delta,shift_enabled=shift_enabled,dwell=int(dw))
                    pred=decode_timeline(a,q,s,ok,pol)
                    imax=max(float((pred[m]>0).mean()) for m in idle_masks)
                    rmax=max(float((pred[m]>0).mean()) for m in rest_masks)
                    if imax>IDLE_BUDGET+1e-12 or rmax>REST_BUDGET+1e-12:continue
                    rec=[float((pred[m]==y[m]).mean()) for m in active]
                    # Prefer useful worst-condition active recall, then mean.
                    key=(min(rec),np.mean(rec),-imax,-rmax,float((pred[ok&(g<2)&(y>=0)]==y[ok&(g<2)&(y>=0)]).mean()),-dw)
                    if best is None or key>best[0]:best=(key,{**pol,"calibration_worst_idle":imax,"calibration_worst_rest":rmax,"calibration_correct_active":rec})
    if best is None:
        return dict(enabled=False,activity=1.,class_conf=1.,shift_margin=0.,shift_enabled=False,dwell=int(dwells[0]),
                    calibration_worst_idle=0.,calibration_worst_rest=0.,calibration_correct_active=[0.,0.])
    return best[1]
