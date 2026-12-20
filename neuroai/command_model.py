"""CPU-friendly covariance classifiers and conservative virtual-command gating."""
import numpy as np
from scipy.signal import butter,sosfiltfilt
from scipy.special import softmax,expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .command_data import RATE,WINDOW,LABELS,quality

BANDS=((4,8),(8,13),(13,20),(20,30),(8,30))


def describe(x,average_reference=True):
    """Fixed window-local log spectral features and regularized spatial covariance."""
    if x.ndim!=3 or x.shape[-1]!=WINDOW or not len(x) or not quality(x).all():
        raise ValueError("Invalid EEG windows.")
    x=np.asarray(x,dtype=np.float64)
    if average_reference:x=x-x.mean(1,keepdims=True)
    x=x-x.mean(2,keepdims=True)
    c=x.shape[1];cov=[];power=[]
    for lo,hi in BANDS:
        z=sosfiltfilt(butter(3,[lo,hi],fs=RATE,btype="bandpass",output="sos"),x,axis=-1)
        z-=z.mean(2,keepdims=True)
        C=z@z.transpose(0,2,1)/WINDOW
        tr=np.trace(C,axis1=1,axis2=2)
        logp=np.log(np.maximum(np.diagonal(C,axis1=1,axis2=2),1e-12))
        # Within-band relative channel amplitudes plus cross-band totals.
        power.append(np.column_stack([logp-logp.mean(1,keepdims=True),np.log(np.maximum(tr,1e-12))]))
        C=C/np.maximum(tr[:,None,None],1e-12)
        cov.append(.95*C+.05*np.eye(c)/c)
    p=np.stack(power,axis=1)
    # Center each band's total against that window's average band power.
    p[:,:,-1]-=p[:,:,-1].mean(1,keepdims=True)
    return np.stack(cov,axis=1).astype(np.float32),p.reshape(len(x),-1)


def concat(items):
    return tuple(np.concatenate([x[j] for x in items]) for j in (0,1))


def sub(f,ix):
    return f[0][ix],f[1][ix]


def matpow(v,exponent=None,log=False):
    d,u=np.linalg.eigh(v.astype(np.float64))
    d=np.maximum(d,1e-9)
    w=np.log(d) if log else d**exponent
    return (u*w[...,None,:])@u.swapaxes(-1,-2)


def geometric_features(f,reference):
    c=f[0].shape[-1];i,j=np.triu_indices(c)
    z=matpow(reference[None]@f[0]@reference[None],log=True)
    vec=(z[...,i,j]*np.where(i==j,1.,np.sqrt(2))).reshape(len(f[0]),-1)
    return np.concatenate((vec,f[1]),axis=1)


def fit_linear(z,y,c):
    scaler=StandardScaler().fit(z)
    model=LogisticRegression(C=c,class_weight="balanced",max_iter=500,random_state=42)
    model.fit(scaler.transform(z),y)
    return {"mean":scaler.mean_,"scale":scaler.scale_,"coef":model.coef_,
            "intercept":model.intercept_,"classes":model.classes_}


def linear_probs(z,state):
    logit=((z-state["mean"])/state["scale"])@state["coef"].T+state["intercept"]
    if logit.shape[1]==1:
        p=expit(logit[:,0]);return np.column_stack((1-p,p))
    return softmax(logit,axis=1)


def fit_hierarchy(f,y):
    if set(y)!=set(range(5)):raise ValueError("Need all five states in training.")
    ref=matpow(f[0].mean(0),-.5);z=geometric_features(f,ref)
    idle=fit_linear(z,(y!=0).astype(int),.02)
    active=y!=0
    intent=fit_linear(z[active],y[active],.03)
    return {"reference":ref,"idle":idle,"intent":intent}


def predict_hierarchy(f,model):
    z=geometric_features(f,model["reference"])
    active=linear_probs(z,model["idle"])[:,1]
    intent=linear_probs(z,model["intent"])
    return np.column_stack((1-active,active[:,None]*intent)),active,intent


def fit_binary(f,y,c,mode):
    ref=matpow(f[0].mean(0),-.5)
    z=f[1] if mode=="spectral" else geometric_features(f,ref)
    return {"reference":ref,"linear":fit_linear(z,y,c),"mode":mode}


def binary_probs(f,m):
    z=f[1] if m["mode"]=="spectral" else geometric_features(f,m["reference"])
    return linear_probs(z,m["linear"])


def choose_gate(active,intent,y):
    """Select once on T validation windows; >=90% idle rejection objective."""
    best=None
    for a in (.5,.65,.8,.9,.95):
        for b in (.35,.5,.65,.8):
            fire=(active>=a)&(intent.max(1)>=b)
            idle=float(fire[y==0].mean())
            correct=float((fire[y!=0]&(intent.argmax(1)[y!=0]+1==y[y!=0])).mean())
            rank=(idle<=.10,correct if idle<=.10 else -idle, -idle,correct)
            if best is None or rank>best[0]:best=(rank,a,b,idle,correct)
    return {"active":best[1],"intent":best[2],"validation_idle_candidate_rate":best[3],
            "validation_correct_active_candidate_rate":best[4]}


class CommandGate:
    """Two consecutive candidate windows and a fixed cooldown; stop clears state."""
    def __init__(self,active, intent, dwell=2,cooldown=3):
        if not (0<=active<=1 and 0<=intent<=1 and dwell>=1 and cooldown>=0):
            raise ValueError("Invalid gate settings.")
        self.active=active;self.intent=intent;self.dwell=dwell;self.cooldown=cooldown
        self.reset()
    def reset(self):
        self.pending=0;self.count=0;self.wait=0
    def step(self,active,intent,valid=True):
        if not valid or not np.isfinite(active) or not np.isfinite(intent).all():
            self.pending=0;self.count=0;self.wait=max(0,self.wait-1);return 0
        if self.wait:
            self.wait-=1;self.pending=0;self.count=0;return 0
        candidate=int(np.argmax(intent))+1 if active>=self.active and max(intent)>=self.intent else 0
        if not candidate:
            self.pending=0;self.count=0;return 0
        if candidate==self.pending:self.count+=1
        else:self.pending=candidate;self.count=1
        if self.count>=self.dwell:
            self.wait=self.cooldown;self.pending=0;self.count=0;return candidate
        return 0
