"""Real EEG/EOG feature caches; historical ocular supervision only."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.io import loadmat
from . import ocular_correction as oc, relative_state_data as d, cognitive_safety_data as cd
from . import state_drift_benchmark as v54, effector_rhythm_data as spectral
ROOT=Path("data/correction_v56")
SCHEMA="v56-ocular-ridge-causal-8hz-v1"

def a2_source(p,day):
    root=cd.ROOT if p in cd.BNCI else v54.ROOT
    src=cd.bnci_manifest(root)[f"sourcedata/A{p:02d}{'T' if day==1 else 'E'}.mat"]
    f=cd.bnci_fetch(src,root)
    blocks=loadmat(f,squeeze_me=True,struct_as_record=False)["data"]
    ids=[cd.BNCI_CHANNELS.index(c) for c in spectral.CHANNELS]
    return src["checksum"],[(b.X[:,ids].T,b.X[:,-3:].T) for b in blocks]

def b2_source(p,day):
    import mne
    path,sha=d.extract_gdf(p,day)
    raw=mne.io.read_raw_gdf(path,verbose="ERROR")
    try:
        if raw.ch_names!=["EEG:C3","EEG:Cz","EEG:C4","EOG:ch01","EOG:ch02","EOG:ch03"] or raw.info["sfreq"]!=250:raise ValueError("Physical montage")
        x=raw.get_data()*1e6
        return sha,x[:3],x[3:]
    finally:raw.close()

def eeg_eog(regime,p,day,prepare=False):
    if regime=="a2":
        rows=d.a2(p,day,prepare);sha,signals=a2_source(p,day)
    elif regime=="b2":
        rows=d.b2(p,day,prepare,allow_partial=p in (1,5));sha,x,e=b2_source(p,day)
        signals=[(x,e)]*len(rows)
    else:raise ValueError("Dataset")
    return rows,sha,signals

def fit(regime,history):
    x=[];e=[]
    for rows,_,signals in history:
        for r,(u,v) in zip(rows,signals,strict=True):
            if r["state"]!="unknown":continue
            if regime=="a2":q=(r["tick"]%4==0)&(r["tick"]>=4)&(r["tick"]+4<=84)
            else:
                if r["run"] not in (2,3):continue
                q=r["tick"]%4==0
            starts=np.rint(r["tick"][q]*250/4).astype(int)
            x.extend(oc.windows(u,starts,250));e.extend(oc.windows(v,starts,250))
    if not x:return oc.OcularRegression()
    return oc.OcularRegression().fit(np.asarray(x),np.asarray(e))

def transform(regime,p,day,source,model,history_sha,prepare=True):
    rows,sha,signals=source
    coeff=None if model.coef is None else hashlib.sha256(model.coef.tobytes()).hexdigest()
    ident=dict(schema=SCHEMA,source=sha,history=history_sha,coef=coeff,fit_n=model.n)
    def build():
        out={}
        for r,(x,e) in zip(rows,signals,strict=True):
            starts=np.rint(r["tick"]*250/4).astype(int);pp=[];cc=[];vv=[];ff=[]
            for j in range(0,len(starts),256):
                u=oc.windows(x,starts[j:j+256],250);v=oc.windows(e,starts[j:j+256],250)
                z,q,f=model.correct(u,v)
                pp.append(oc.power(u,250,regime=="a2"));cc.append(oc.power(z,250,regime=="a2"));vv.append(q);ff.append(f)
            i=r["run"];out.update({f"{i}_raw_power":np.concatenate(pp),f"{i}_fixed_power":np.concatenate(cc),f"{i}_verified":np.concatenate(vv),f"{i}_fraction":np.concatenate(ff),f"{i}_tick":r["tick"]})
        return out
    z=d.cache(ROOT,f"{regime}-{p}-{day}",ident,build,prepare)
    out=[]
    for r in rows:
        i=r["run"];assert np.array_equal(z[f"{i}_tick"],r["tick"])
        a=z[f"{i}_raw_power"];b=z[f"{i}_fixed_power"]
        raw=d.feature_arrays(a,r["eye"]);fixed=d.feature_arrays(b,r["eye"])
        out.append(dict(r,**{"raw_abs":raw["motor_abs"],"raw_rel":raw["motor_rel"],"fixed_abs":fixed["motor_abs"],"fixed_rel":fixed["motor_rel"],"raw_power":a,"fixed_power":b,"verified":z[f"{i}_verified"]&raw["ok"]&fixed["ok"],"fraction":z[f"{i}_fraction"]}))
    return out
