"""v1.6 CPU algorithm comparison primitives. Scores only; no actuation.

The masked paired denoiser is linear/reduced-rank self-supervision, not an
EEG foundation model. Log-Euclidean means are computed in the aligned SPD
log coordinates. All filters operate on completed windows only.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from .command_data import CHANNELS, WINDOW, RATE, quality
from .command_model import BANDS

PERSONAL_WEIGHTS=(0.,.25,.5,.75)
EMA_CURRENT=.65
N_COV=len(CHANNELS)*(len(CHANNELS)+1)//2
GEOMETRY_DIM=len(BANDS)*N_COV
CANDIDATES=("baseline","temporal","self_supervised","riemannian","personalized","adaptive_filter","combined")
METHODS=CANDIDATES+("calibration_selected",)
CONF_GRID=(0.,.3,.4,.5,.6,.7,.8,.9)
ACT_GRID=(0.,.4,.5,.6,.7,.8,.9,.95,.98)


def adaptive_filter(windows):
    """Per-channel spectral subtraction; estimate white noise from 45–100 Hz.

    A 20% power floor and unity-gain ceiling bound the shrinkage. This is not
    a universal artifact remover. Fall back to raw on a failed quality screen.
    Only the samples inside each completed window are used.
    """
    x=np.asarray(windows,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(len(CHANNELS),WINDOW) or not len(x) or not quality(x).all():
        raise ValueError("Expected quality-valid EEG windows.")
    centered=x-x.mean(-1,keepdims=True)
    f=np.fft.rfftfreq(WINDOW,1/RATE)
    v=np.fft.rfft(centered,axis=-1)
    power=np.abs(v)**2
    noise=np.median(power[..., (f>=45)&(f<=100)],axis=-1,keepdims=True)/np.log(2.)
    gain=np.sqrt(np.clip(1.-noise/np.maximum(power,1e-12),.2,1.))
    out=np.fft.irfft(v*gain,n=WINDOW,axis=-1).astype(np.float32)
    # Keep raw DC value for a transparent comparison (descriptors center it).
    out+=x.mean(-1,keepdims=True)
    ok=quality(out);out[~ok]=x[~ok]
    return out


def checked_scores(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=5 or not len(p) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError("Expected normalized five-state scores.")
    return p


def causal_scores(scores,valid,*,current=EMA_CURRENT):
    """EMA at the completed-window cadence; invalid windows reset history.

    Input is compressed to valid rows, but the full chronology is retained
    via valid. Call separately per recording. No cue, trial, or future input.
    """
    p=checked_scores(scores);v=np.asarray(valid)
    if v.ndim!=1 or v.dtype!=bool or v.sum()!=len(p) or not 0<current<=1:
        raise ValueError("Invalid stream or EMA coefficient.")
    out=np.empty_like(p);last=None;j=0
    for ok in v:
        if not ok:last=None;continue
        last=p[j].copy() if last is None else current*p[j]+(1-current)*last
        out[j]=last;j+=1
    return out


def _matrix(z):
    z=np.asarray(z,dtype=np.float32)
    if z.ndim!=2 or not len(z) or not np.isfinite(z).all():raise ValueError("Expected finite descriptors.")
    return z


@dataclass(frozen=True)
class PairedDenoiser:
    scaler: StandardScaler
    pca: PCA
    ridge: Ridge
    def features(self,z):
        x=np.clip(self.scaler.transform(_matrix(z)),-8,8).astype(np.float32)
        # Keep the original descriptor as a residual branch. Embedding is
        # predicted without any artificial masking at inference.
        return np.concatenate([x,self.ridge.predict(x).astype(np.float32)],axis=1)


def fit_paired_denoiser(clean,noisy,*,seed=160,dim=64,mask_rate=.25):
    """Masked noisy-to-clean PCA-target regression, source pairs only.

    No labels accepted. Masking and noisy augmentation are the prediction
    task. The clean PCA basis and ridge decoder never see target/E data.
    """
    a=_matrix(clean);b=_matrix(noisy)
    if a.shape!=b.shape or len(a)<8 or not 0<mask_rate<1 or dim<1:raise ValueError("Invalid source pairs.")
    scaler=StandardScaler().fit(a)
    x=np.clip(scaler.transform(a),-8,8).astype(np.float32)
    q=np.clip(scaler.transform(b),-8,8).astype(np.float32)
    pca=PCA(n_components=min(dim,len(x)-1,x.shape[1]),svd_solver="randomized",random_state=seed)
    target=pca.fit_transform(x)
    rng=np.random.default_rng(seed)
    # Both clean and noisy inputs are independently masked. Reconstruction
    # target is a compact, clean latent, not a supervised class.
    obs=np.concatenate([x,q]);obs[rng.random(obs.shape)<mask_rate]=0
    reg=Ridge(alpha=10.,solver="cholesky").fit(obs,np.concatenate([target,target]))
    return PairedDenoiser(scaler,pca,reg)


def balanced_weights(y,classes,total):
    y=np.asarray(y)
    if y.ndim!=1 or set(y)!=set(range(classes)):raise ValueError("Every class must occur.")
    return total/(classes*np.bincount(y.astype(int),minlength=classes)[y.astype(int)])


@dataclass(frozen=True)
class LinearScores:
    scaler: StandardScaler
    model: LogisticRegression
    def predict(self,z):
        return self.model.predict_proba(self.scaler.transform(_matrix(z)))


def fit_linear_transfer(sx,sy,tx,ty,*,personal=False,weight=.25):
    sx=_matrix(sx);tx=_matrix(tx);sy=np.asarray(sy);ty=np.asarray(ty)
    if len(sx)!=len(sy) or len(tx)!=len(ty) or sx.shape[1]!=tx.shape[1] or not 0<weight<1:
        raise ValueError("Invalid source/target alignment.")
    scaler=StandardScaler().fit(sx)
    if personal:
        x=tx;y=ty;w=balanced_weights(ty,5,len(ty))
    else:
        x=np.concatenate([sx,tx]);y=np.concatenate([sy,ty]);n=len(y)
        w=np.concatenate([balanced_weights(sy,5,n*(1-weight)),balanced_weights(ty,5,n*weight)])
    model=LogisticRegression(C=.02,max_iter=400,random_state=143)
    return LinearScores(scaler,model.fit(scaler.transform(x),y,sample_weight=w))


@dataclass(frozen=True)
class LogEuclideanCentroids:
    centers: np.ndarray
    scales: np.ndarray
    sharpness: float
    def predict(self,z):
        z=_matrix(z)
        if z.shape[1]<GEOMETRY_DIM:raise ValueError("Missing covariance coordinates.")
        x=z[:,:GEOMETRY_DIM].reshape(len(z),len(BANDS),N_COV)
        d=((x[:,None]-self.centers[None])**2).sum(-1)/self.scales
        return softmax(-self.sharpness*d.mean(-1),axis=1)


def fit_riemannian(sx,sy,tx,ty):
    """Five-band log-Euclidean MDM; class-specific SPD means in log space.

    The scaled upper triangle is an isometry for the symmetric Frobenius
    norm. Centers average source/target logs 75/25 by class, and band
    distances are normalized by source within-class dispersion.
    """
    sx=_matrix(sx);tx=_matrix(tx);sy=np.asarray(sy);ty=np.asarray(ty)
    if sx.shape[1]<GEOMETRY_DIM or tx.shape[1]!=sx.shape[1] or len(sx)!=len(sy) or len(tx)!=len(ty) or set(sy)!=set(range(5)) or set(ty)!=set(range(5)):
        raise ValueError("Invalid five-state covariance data.")
    s=sx[:,:GEOMETRY_DIM].reshape(len(sx),len(BANDS),N_COV)
    t=tx[:,:GEOMETRY_DIM].reshape(len(tx),len(BANDS),N_COV)
    sc=np.stack([s[sy==k].mean(0) for k in range(5)])
    tc=np.stack([t[ty==k].mean(0) for k in range(5)])
    centers=.75*sc+.25*tc
    dispersion=np.maximum(np.mean([((s[sy==k]-sc[k])**2).sum(-1).mean(0) for k in range(5)],axis=0),1e-6)
    # Scale scores by class-center separation; fit solely from training.
    pair=((centers[:,None]-centers[None])**2).sum(-1)/dispersion
    sep=float(pair.mean(-1)[np.triu_indices(5,1)].mean())
    return LogEuclideanCentroids(centers,dispersion,1./max(sep,.05))


def ba(y,p):
    p=checked_scores(p);y=np.asarray(y)
    if y.shape!=(len(p),) or set(y)!=set(range(5)):raise ValueError("All states required.")
    return float(np.mean([(p.argmax(1)[y==k]==k).mean() for k in range(5)]))


def choose_personal_weight(y,baseline,personal):
    # No evaluation score accepted by this function; caller supplies T OOF.
    return max(PERSONAL_WEIGHTS,key=lambda w:(ba(y,(1-w)*baseline+w*personal),-w))


def joint_decisions(p,confidence,activity,threshold,guard):
    p=checked_scores(p);a=np.asarray(activity);g=np.asarray(guard)
    if a.shape!=(len(p),) or g.shape!=(len(p),) or g.dtype!=bool or not np.isfinite(a).all() or ((a<0)|(a>1)).any() or not 0<=confidence<=1 or not 0<=threshold<=1:
        raise ValueError("Invalid rejection policy.")
    state=p.argmax(1)
    return np.where((p.max(1)>=confidence)&g&((state==0)|(a>=threshold)),state,-1)


def choose_policy(y,p,a,g,rp,ra,rg):
    """T grouped OOF and separate rest validation; no test data.

    Maximize correctly accepted active fraction with <=10% task idle and
    <=2% external-rest active classification. If infeasible, minimize excess.
    """
    y=np.asarray(y);p=checked_scores(p);rp=checked_scores(rp)
    if y.shape!=(len(p),) or set(y)!=set(range(5)):raise ValueError("All T states required.")
    best=None
    for c in CONF_GRID:
        for t in ACT_GRID:
            d=joint_decisions(p,c,a,t,g);r=joint_decisions(rp,c,ra,t,rg)
            idle=(d[y==0]>0).mean();rest=(r>0).mean();recall=(d[y>0]==y[y>0]).mean()
            excess=max(0,idle-.10)+max(0,rest-.02)
            key=(-excess,recall,(d==y).mean(),-rest,-idle,-c,-t)
            if best is None or key>best[0]:best=(key,c,t,float(idle),float(rest),float(recall))
    return dict(confidence=best[1],activity=best[2],calibration_idle_active=best[3],
                validation_rest_active=best[4],calibration_correct_active=best[5])


def compose_scores(baseline,ssl,riemannian,personal,filtered,valid,weight):
    """All five interventions plus the calibration-chosen blend."""
    base=checked_scores(baseline);p=checked_scores(personal)
    personalized=(1-weight)*base+weight*p
    mix=(checked_scores(ssl)+checked_scores(riemannian)+personalized+checked_scores(filtered))/4
    return dict(baseline=base,temporal=causal_scores(base,valid),
                self_supervised=ssl,riemannian=riemannian,personalized=personalized,
                adaptive_filter=filtered,combined=causal_scores(mix,valid))
