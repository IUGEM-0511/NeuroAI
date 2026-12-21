"""v1.9 noise-floor features, paired perturbation regularization and causal gates.

Classifies cue-defined activity only. No physical commands or verified intent.
"""
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .command_data import RATE,WINDOW,CHANNELS,quality
from .temporal_transformer import context_indices
from .dual_stage import (_balanced, checked_motor, confirm_candidates, IDLE_BUDGET, REST_BUDGET, MIN_GROUP)

BANDS=((4,8),(8,13),(13,20),(20,30),(8,30))
HISTORY=4
CONSISTENCY=4.
ACTIVITY_GRID=(.50,.60,.70,.75,.80,.85,.90,.93,.95,.97,.99)
CONF_GRID=(.30,.40,.50,.60,.70,.80,.90)
DYNAMIC_SLOPES=(0.,.05,.10,.20)

def mixed_artifact(n,rng):
    """Seeded continuous *simulated* artifacts, not measured EOG/EMG.
    White SD 5 uV, 50-Hz sinusoid, frontal slow pulses and high-band bursts.
    """
    if n<WINDOW:raise ValueError("Recording too short.")
    c=len(CHANNELS);t=np.arange(n)/RATE
    x=rng.normal(0,5,(n,c))
    x+=8*np.sin(2*np.pi*50*t[:,None]+rng.uniform(0,2*np.pi,(1,c)))
    front=np.exp(-np.arange(c)/6)
    for center in rng.uniform(0,n/RATE,max(1,int(n/RATE/5))):
        x+=rng.choice((-1,1))*25*np.exp(-.5*((t-center)/.16)**2)[:,None]*front
    e=sosfiltfilt(butter(3,[35,80],fs=RATE,btype="bandpass",output="sos"),rng.normal(size=(n,c)),axis=0)
    e/=np.maximum(e.std(0),1e-9)
    envelope=np.zeros(n)
    for center in rng.uniform(0,n/RATE,max(1,int(n/RATE/4))):
        envelope=np.maximum(envelope,np.exp(-.5*((t-center)/.24)**2))
    return x+12*envelope[:,None]*e

def floor_spectral(windows):
    """CAR spectral power with conservative flat-floor subtraction.
    Estimate floor from 65–100 Hz median per channel (a heuristic, *not* a
    measured noise estimate); subtract at most 75% of each band's energy.
    Relative spatial and inter-band power suppress global scale drift.
    """
    w=np.asarray(windows,dtype=np.float64)
    if w.ndim!=3 or w.shape[1:]!=(len(CHANNELS),WINDOW) or not len(w) or not quality(w).all():
        raise ValueError("Expected quality-valid EEG windows.")
    w=w-w.mean(1,keepdims=True);w-=w.mean(2,keepdims=True)
    f=np.fft.rfftfreq(WINDOW,1/RATE)
    p=np.abs(np.fft.rfft(w*np.hanning(WINDOW),axis=-1))**2
    floor=np.median(p[..., (f>=65)&(f<100)],axis=-1)/np.log(2)
    out=[]
    for lo,hi in BANDS:
        ix=(f>=lo)&(f<hi);power=p[...,ix].sum(-1)
        deb=np.maximum(power-.99*floor*ix.sum(),.25*power)
        lp=np.log(np.maximum(deb,1e-10))
        out.append(np.column_stack((lp-lp.mean(1,keepdims=True),np.log(np.maximum(deb.sum(1),1e-10)))))
    x=np.stack(out,axis=1)
    x[:,:,-1]-=x[:,:,-1].mean(1,keepdims=True)
    return x.reshape(len(w),-1).astype(np.float32)

@dataclass(frozen=True)
class RobustReference:
    center:np.ndarray
    scale:np.ndarray
    low:np.ndarray
    high:np.ndarray

    @classmethod
    def fit(cls,spectral,diag):
        p=np.asarray(spectral);d=np.asarray(diag)
        if p.ndim!=2 or p.shape[1]!=90 or d.shape!=(len(p),4) or len(p)<30 or not np.isfinite(p).all() or not np.isfinite(d).all():
            raise ValueError("Need clean unlabeled calibration EEG.")
        center=np.median(p,axis=0)
        scale=np.maximum(1.4826*np.median(np.abs(p-center),axis=0),.15)
        low=np.quantile(d,.5,axis=0);high=np.maximum(np.quantile(d,.95,axis=0),low+.05)
        return cls(center,scale,low,high)

    def severity(self,diag):
        d=np.asarray(diag)
        if d.ndim!=2 or d.shape[1]!=4 or not np.isfinite(d).all():raise ValueError("Invalid quality diagnostics.")
        # Continuous reference-normalized excess, *not* an identified artifact label.
        return np.clip(((d-self.low)/(self.high-self.low)-.5)/1.5,0,1).max(1)

def robust_features(z,spectral,valid,ref):
    """Multiband log-covariance + corrected spectral + causal temporal contrasts.
    17 tangent diagonals per band; preserve spatial covariance of central pairs.
    Four completed windows. No future samples, reset on invalid windows.
    """
    z=np.asarray(z);p=np.asarray(spectral);ok=np.asarray(valid)
    c=len(CHANNELS);i,j=np.triu_indices(c);d=len(i)
    if z.shape!=(int(ok.sum()),5*d+90) or p.shape!=(len(z),90) or ok.ndim!=1 or ok.dtype!=bool or not np.isfinite(z).all() or not np.isfinite(p).all():
        raise ValueError("Invalid robust activity input.")
    geo=z[:,:5*d].reshape(len(z),5,d)
    # Spatial covariance across C3, Cz, C4 and nearby central electrodes.
    central=np.array([5,6,7,8,9,10,11])
    sel=(i==j)|(np.isin(i,central)&np.isin(j,central))
    geo=geo[:,1:4,sel].reshape(len(z),-1)
    corrected=np.clip((p-ref.center)/ref.scale,-8,8)
    base=np.column_stack((geo,corrected,z[:,-90:])).astype(np.float32)
    ix=context_indices(ok,HISTORY);present=ix>=0
    history=base[np.maximum(ix,0)]*present[...,None]
    mean=history.sum(1)/present.sum(1,keepdims=True)
    # Use contrasts on corrected spectral and covariance diagonal subspace,
    # avoiding an absolute time-within-trial feature.
    return np.column_stack((base,mean,base-mean)).astype(np.float32)

@dataclass(frozen=True)
class ConsistentHead:
    scaler:StandardScaler
    transform:np.ndarray
    model:LogisticRegression
    def predict(self,x):
        z=np.clip(self.scaler.transform(x),-8,8)
        return self.model.predict_proba(z@self.transform)

def fit_consistent(sx,sy,tx,ty,rest,pair_clean,pair_noisy,*,penalty=CONSISTENCY):
    """Paired source-only perturbation penalty.
    With standardized features D = perturbation-clean, use (I+lambda D'D/n)^-1/2
    before L2-logistic fitting. Equivalent coefficient penalty discourages
    changes to log-odds along observed perturbation directions. No labels
    or evaluation data in the penalty; task/rest weighting as in v1.8.
    """
    sx=np.asarray(sx);sy=(np.asarray(sy)>0).astype(int);ty=(np.asarray(ty)>0).astype(int)
    if set(sy)!={0,1} or set(ty)!={0,1} or not len(rest) or not 0<=penalty<=100:
        raise ValueError("Need both task states, rest, and valid penalty.")
    a=np.asarray(pair_clean);b=np.asarray(pair_noisy)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=sx.shape[1] or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Need paired clean/perturbed source windows.")
    sc=StandardScaler().fit(sx)
    if penalty:
        delta=np.clip(sc.transform(b),-8,8)-np.clip(sc.transform(a),-8,8)
        gram=delta.T@delta/len(delta)
        ev,u=np.linalg.eigh(gram.astype(np.float64))
        tr=((u*(1+penalty*np.maximum(ev,0))**-.5)@u.T).astype(np.float32)
    else:tr=np.eye(sx.shape[1],dtype=np.float32)
    x=np.concatenate([sx,tx,rest]);y=np.concatenate([sy,ty,np.zeros(len(rest),int)])
    n=len(y);w=np.concatenate([_balanced(sy,n*.50),_balanced(ty,n*.40),np.full(len(rest),n*.10/len(rest))])
    model=LogisticRegression(C=.015,max_iter=400,random_state=190).fit(np.clip(sc.transform(x),-8,8)@tr,y,sample_weight=w)
    return ConsistentHead(sc,tr,model)

def dynamic_decisions(a,q,strata,severity,valid,policy):
    """Causal window classification; severity raises, never lowers threshold.
    Gross shift / sparse shifted calibration / invalid windows must abstain.
    No online label use or threshold learning from E data.
    """
    q=checked_motor(q);a=np.asarray(a);s=np.asarray(strata);r=np.asarray(severity);ok=np.asarray(valid)
    if a.shape!=(len(q),) or s.shape!=a.shape or r.shape!=a.shape or ok.ndim!=1 or ok.dtype!=bool or ok.sum()!=len(a) or not np.isfinite(a).all() or not np.isfinite(r).all() or ((a<0)|(a>1)|(r<0)|(r>1)).any() or not np.isin(s,(-1,0,1)).all():
        raise ValueError("Invalid dynamic gate streams.")
    base=float(policy["activity"]);conf=float(policy["class_conf"]);slope=float(policy["slope"])
    if not .5<=base<=1 or not .25<=conf<=1 or not 0<=slope<=.25:raise ValueError("Invalid policy.")
    c=np.full(len(a),-1,int)
    if policy["enabled"]:
        allow=(s==0)|((s==1)&policy["shift_enabled"])
        at=np.minimum(base+slope*r,.999)
        c[allow&(a<=1-at)]=0
        use=allow&(a>=at)&(q.max(1)>=conf)
        c[use]=q.argmax(1)[use]+1
    out=np.full(len(ok),-1,int);out[ok]=c
    return confirm_candidates(out,int(policy["dwell"]))

def choose_dynamic(streams,*,slopes=DYNAMIC_SLOPES,groups=(0,1,2),min_group=MIN_GROUP):
    """OOF task and disjoint rest-only grid. Worst supported group budgets.
    Maximize worst clean, white and mixed correct-active recall, then mean.
    Equal search grids for static/dynamic; slope=0 nested in dynamic grid.
    """
    aa=[];qq=[];ss=[];rr=[];oo=[];yy=[];gg=[]
    for r in streams:
        ok=r["ok"]
        aa.append(r["a"]);qq.append(r["q"]);ss.append(r["strata"]);rr.append(r["severity"])
        oo.append(np.r_[ok,False]);yy.append(np.r_[r["truth"],-1]);gg.append(np.r_[np.full(len(ok),r["group"]),-1])
    a=np.concatenate(aa);q=checked_motor(np.concatenate(qq));s=np.concatenate(ss);r=np.concatenate(rr);ok=np.concatenate(oo);y=np.concatenate(yy);g=np.concatenate(gg)
    sf=np.full(len(ok),-2,int);sf[ok]=s
    idle=[ok&(g==k)&(y==0) for k in groups];active=[ok&(g==k)&(y>0) for k in groups]
    rest=[ok&(g==k) for k in (3,4)]
    if any(not m.any() for m in idle+active+rest):raise ValueError("Missing calibration group.")
    shift_enabled=all(int((np.logical_or.reduce(m)&(sf==1)).sum())>=min_group for m in (idle,active,rest))
    im=idle+[m&(sf==k) for m in idle for k in (0,1) if int((m&(sf==k)).sum())>=min_group]
    rm=rest+[m&(sf==k) for m in rest for k in (0,1) if int((m&(sf==k)).sum())>=min_group]
    best=None
    for at in ACTIVITY_GRID:
        for ct in CONF_GRID:
            for slope in slopes:
                for dwell in (1,2):
                    pol=dict(enabled=True,activity=at,class_conf=ct,slope=slope,shift_enabled=shift_enabled,dwell=dwell)
                    pred=dynamic_decisions(a,q,s,r,ok,pol)
                    imax=max(float((pred[m]>0).mean()) for m in im);rmax=max(float((pred[m]>0).mean()) for m in rm)
                    if imax>IDLE_BUDGET+1e-12 or rmax>REST_BUDGET+1e-12:continue
                    rec=[float((pred[m]==y[m]).mean()) for m in active]
                    key=(min(rec),np.mean(rec),-imax,-rmax,-dwell,-slope)
                    if best is None or key>best[0]:best=(key,{**pol,"calibration_worst_idle":imax,"calibration_worst_rest":rmax,"calibration_correct_active":rec})
    if best is None:return dict(enabled=False,activity=1.,class_conf=1.,slope=0.,shift_enabled=False,dwell=1,calibration_worst_idle=0.,calibration_worst_rest=0.,calibration_correct_active=[0.]*len(groups))
    return best[1]
