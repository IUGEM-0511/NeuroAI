"""Noise-aware feature transfer and background-exposure abstention.

Research classification only, not an intent detector or command policy.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .command_data import CHANNELS,WINDOW,quality
from .command_model import concat,describe
from .sample_efficient import aligned_vectors,fit_weighted,balanced_weights,descriptors_for,WeightedClassifier
from .transfer_model import Alignment,fit_alignment
from .signal_guard import SignalShiftGuard
from .robust_transfer import trial_split,temperature_scale,fit_temperature,choose_threshold,checked_scores

AUGMENT_SD_RANGE=(3.,18.)
GATE_THRESHOLDS=(.4,.5,.6,.7,.8,.9,.95,.98)
MIN_ACTIVE_RECALL=.40
TARGET_WEIGHT=.25


def augment(windows,rng):
    """One deterministic per-window white-noise copy, 3–18 microvolt SD."""
    x=np.asarray(windows,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(len(CHANNELS),WINDOW) or not len(x) or not quality(x).all():
        raise ValueError("Expected quality-valid EEG windows.")
    sd=rng.uniform(*AUGMENT_SD_RANGE,size=(len(x),1,1)).astype(np.float32)
    return (x+rng.normal(size=x.shape).astype(np.float32)*sd).astype(np.float32)


def augment_features(windows,labels,reference,rng):
    """Discard newly invalid perturbed windows; same labels for retained copies."""
    y=np.asarray(labels)
    if y.shape!=(len(windows),) or not np.isin(y,np.arange(5)).all():
        raise ValueError("Invalid labels.")
    x=augment(windows,rng);ok=quality(x)
    if not ok.any():raise ValueError("No valid augmented windows.")
    return aligned_vectors(descriptors_for(x[ok]),reference),y[ok],ok


def _weights_background(y,rest_count,total):
    """Equal active/background mass; split background between MI idle and external rest."""
    y=np.asarray(y)
    if set(y)!={0,1}:raise ValueError("Both task states required.")
    if rest_count<0:raise ValueError("Invalid rest count.")
    idle_mass=.25 if rest_count else .5
    w=np.where(y==1,total*.5/(y==1).sum(),total*idle_mass/(y==0).sum())
    if rest_count:w=np.concatenate((w,np.full(rest_count,total*.25/rest_count)))
    return w


def fit_background(sx,sy,tx,ty,rest=None):
    """Binary activity proxy. Rest training may be absent for the MI-only control."""
    sx=np.asarray(sx);tx=np.asarray(tx);sy=np.asarray(sy);ty=np.asarray(ty)
    if (sx.ndim!=2 or tx.ndim!=2 or sx.shape[1]!=tx.shape[1]
        or sy.shape!=(len(sx),) or ty.shape!=(len(tx),)
        or not np.isfinite(sx).all() or not np.isfinite(tx).all()
        or not np.isin(sy,np.arange(5)).all() or not np.isin(ty,np.arange(5)).all()):
        raise ValueError("Invalid task arrays.")
    sy=(sy>0).astype(int);ty=(ty>0).astype(int)
    if rest is None:rest=np.empty((0,sx.shape[1]))
    rest=np.asarray(rest)
    if rest.ndim!=2 or rest.shape[1]!=sx.shape[1] or not np.isfinite(rest).all():
        raise ValueError("Invalid external rest vectors.")
    # Scale from source MI only, neither target nor validation/rest-test data.
    scale=StandardScaler().fit(sx);n=len(sx)+len(tx)+len(rest)
    weight=np.concatenate((_weights_background(sy,len(rest),n*(1-TARGET_WEIGHT)),
                           balanced_weights(ty,2,n*TARGET_WEIGHT)))
    features=scale.transform(np.concatenate([sx,rest,tx]))
    labels=np.concatenate([sy,np.zeros(len(rest),dtype=int),ty])
    model=LogisticRegression(C=.02,max_iter=400,random_state=151).fit(features,labels,sample_weight=weight)
    return WeightedClassifier(scale,model,2)


def gate_threshold(y,active_scores,rest_scores):
    """Use trial-held-out T labels and distinct validation rest recordings only."""
    y=np.asarray(y);p=np.asarray(active_scores);r=np.asarray(rest_scores)
    if (y.shape!=p.shape or y.ndim!=1 or not np.isin(y,np.arange(5)).all() or
        not (y>0).any() or not (y==0).any() or r.ndim!=1 or not len(r)
        or not np.isfinite(p).all() or not np.isfinite(r).all()
        or ((p<0)|(p>1)).any() or ((r<0)|(r>1)).any()):
        raise ValueError("Invalid calibration scores.")
    feasible=[];fallback=[]
    for t in GATE_THRESHOLDS:
        recall=float((p[y>0]>=t).mean());idle=float((p[y==0]>=t).mean());false_rest=float((r>=t).mean())
        # Prefer low rest and within-task idle acceptance, then higher active recall.
        key=(.5*false_rest+.5*idle,-recall,t)
        if recall>=MIN_ACTIVE_RECALL:feasible.append((key,t))
        fallback.append(((-recall,key),t))
    return min(feasible)[1] if feasible else min(fallback)[1]


def apply_policy(scores,confidence,guard_mask,activity_scores,activity_threshold):
    """Classify or abstain; no accepted active state unless all checks pass."""
    p=checked_scores(scores);guard=np.asarray(guard_mask);act=np.asarray(activity_scores)
    if (guard.shape!=(len(p),) or guard.dtype!=bool or act.shape!=(len(p),)
        or not np.isfinite(act).all() or ((act<0)|(act>1)).any()
        or not 0<=confidence<=1 or not 0<=activity_threshold<=1):
        raise ValueError("Invalid mask/threshold.")
    states=p.argmax(1)
    confident=p.max(1)>=confidence
    accepted=confident&guard&((states==0)|(act>=activity_threshold))
    return np.where(accepted,states,-1),accepted


@dataclass(frozen=True)
class NoiseAwareModel:
    classifier: WeightedClassifier
    clean_classifier: WeightedClassifier
    activity: WeightedClassifier
    activity_mi_only: WeightedClassifier
    temperature: float
    confidence: float
    activity_threshold: float
    mi_threshold: float

    def scores(self,z):
        return temperature_scale(self.classifier.predict(z),self.temperature)

    def predict(self,z,guard_mask):
        p=self.scores(z)
        state,ok=apply_policy(p,self.confidence,guard_mask,self.activity.predict(z)[:,1],self.activity_threshold)
        return p,state,ok


def fit_noise_aware(sx,sy,sa,say,tx,ty,ta,tay,ta_ids,trials,rest_train,rest_validate):
    """Fit 2 trial-grouped calibration passes; external rest train/validation disjoint."""
    tx=np.asarray(tx);ty=np.asarray(ty);ta=np.asarray(ta);tay=np.asarray(tay);ta_ids=np.asarray(ta_ids)
    if ta_ids.shape!=(len(ta),) or tay.shape!=(len(ta),) or not np.issubdtype(ta_ids.dtype,np.integer):
        raise ValueError("Augmented target rows need original integer row indices.")
    if (ta_ids<0).any() or (ta_ids>=len(tx)).any() or not np.array_equal(tay,ty[ta_ids]):
        raise ValueError("Augmented target provenance mismatch.")
    sx=np.asarray(sx);sy=np.asarray(sy)
    s_all=np.concatenate([sx,sa]);y_all=np.concatenate([sy,say])
    splits=trial_split(ty,trials)
    oof=np.empty((len(ty),5));oof_gate=np.empty(len(ty));oof_mi=np.empty(len(ty))
    r_gate=[];r_mi=[]
    for val in splits:
        train=~val;ta_train=train[ta_ids]
        z=np.concatenate([tx[train],ta[ta_train]]);y=np.concatenate([ty[train],tay[ta_train]])
        model=fit_weighted(s_all,y_all,z,y)
        bg=fit_background(s_all,y_all,z,y,rest_train)
        mi=fit_background(s_all,y_all,z,y)
        oof[val]=model.predict(tx[val]);oof_gate[val]=bg.predict(tx[val])[:,1];oof_mi[val]=mi.predict(tx[val])[:,1]
        r_gate.append(bg.predict(rest_validate)[:,1]);r_mi.append(mi.predict(rest_validate)[:,1])
    t=fit_temperature(ty,oof);confidence=choose_threshold(ty,temperature_scale(oof,t))
    threshold=gate_threshold(ty,oof_gate,np.mean(r_gate,axis=0))
    mi_threshold=gate_threshold(ty,oof_mi,np.mean(r_mi,axis=0))
    z=np.concatenate([tx,ta]);y=np.concatenate([ty,tay])
    return NoiseAwareModel(fit_weighted(s_all,y_all,z,y),fit_weighted(sx,sy,tx,ty),
                           fit_background(s_all,y_all,z,y,rest_train),fit_background(s_all,y_all,z,y),
                           t,confidence,threshold,mi_threshold)


@dataclass(frozen=True)
class NoiseAwareTransferClassifier:
    """Classification-only local API. External rest train and validation must be separate people."""
    model: NoiseAwareModel
    reference: Alignment
    shift_guard: SignalShiftGuard

    @classmethod
    def fit(cls,source_recordings,target_reference,target_labeled,target_labels,target_trial_ids,
            external_rest_train,external_rest_validate,*,consent=False):
        if consent is not True:raise ValueError("Explicit EEG processing authority required.")
        rows=list(source_recordings)
        if len(rows)<2:raise ValueError("At least two distinct source participants needed.")
        sx=[];sy=[];sa=[];say=[]
        for i,(windows,labels,ref_windows) in enumerate(rows):
            ref=fit_alignment(descriptors_for(ref_windows));y=np.asarray(labels)
            sx.append(aligned_vectors(descriptors_for(windows),ref));sy.append(y)
            a,ay,_=augment_features(windows,y,ref,np.random.default_rng(15001+i))
            sa.append(a);say.append(ay)
        ref=fit_alignment(descriptors_for(target_reference));ty=np.asarray(target_labels)
        tz=aligned_vectors(descriptors_for(target_labeled),ref)
        ta,tay,ok=augment_features(target_labeled,ty,ref,np.random.default_rng(15999))
        rt=aligned_vectors(descriptors_for(external_rest_train),ref)
        rv=aligned_vectors(descriptors_for(external_rest_validate),ref)
        model=fit_noise_aware(np.concatenate(sx),np.concatenate(sy),np.concatenate(sa),np.concatenate(say),
                             tz,ty,ta,tay,np.flatnonzero(ok),target_trial_ids,rt,rv)
        return cls(model,ref,SignalShiftGuard.fit(target_reference))

    def predict(self,windows):
        z=aligned_vectors(descriptors_for(windows),self.reference)
        return self.model.predict(z,self.shift_guard.accept(windows))
