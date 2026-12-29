"""Fischer 2017 ORA private non-commercial research audit, no data bundled.

SSMT cue-triggered successful/failed stopping and CTMT planned final taps.
Preprocessed source; no causal-filter or subjective authorization guarantee.
Only aggregate metrics are written. CTMT final pressure tap is a behavioral
endpoint, not the exact onset of motor quiescence. Reject suspected overlap.
"""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import periodogram
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
FIT=(1,2,3,4,5);HELD=(6,7,8)
EEG=("contM1","ipsiM1","Cz","Fz","Pz")
SHA="58940edbb5e048b329855d0eb47dfbfa9041e88e39fe81e4102ecbe2da410149"

def verify(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    if h.hexdigest()!=SHA:raise ValueError("unexpected archive bytes")
    return h.hexdigest()

def valid_trials(e,channels=EEG):
    n=len(np.atleast_1d(e["stopSig_times"]))
    good=np.asarray(e["outlier"])==0
    masks=e["lastTap_EEG_outl"]
    for c in channels:
        z=np.asarray(masks[c]);assert z.shape==(n,)
        good&=z==0
    return good

def duplicate_timing(a,b):
    # Unequal recordings may nevertheless share the exact sequence intervals.
    n=min(len(a),len(b),9)
    return n>=5 and np.max(np.abs(np.diff(a[:n])-np.diff(b[:n])))<.001

def planned_terminal(e,i):
    """Two observed post-cue taps, followed by a new trial after a clear gap."""
    idx=int(e["lastRegular_tap_idx"][i])-1;t=np.asarray(e["taps_times"]);nr=np.asarray(e["taps_nr"])
    cue=float(e["stopSig_times"][i])
    if idx<0 or idx+3>=len(t) or abs(t[idx]-e["lastRegular_tap_time"][i])>.002:return None
    if not (t[idx]<cue<t[idx+1]<t[idx+2]<=cue+2.5 and t[idx+3]-t[idx+2]>=2.0):return None
    if not (int(nr[idx+1])==int(nr[idx])+1 and int(nr[idx+2])==int(nr[idx])+2 and nr[idx+3]==1):return None
    return float(t[idx+2]),float(t[idx])

def waveform(w,t,pre=.20,post=.15):
    fs=w["sampleRate"]
    if fs!=1000:raise ValueError("sampling rate")
    a=int(round((t-pre)*fs));b=int(round(t*fs));c=int(round((t+post)*fs))
    if a<0 or c>len(w["Cz"]):return None
    x=np.stack([np.asarray(w[k][a:c],float) for k in EEG+("FDI","Goni","Pres")],axis=1)
    if not np.isfinite(x).all() or np.any(np.std(x,axis=0)<1e-10):return None
    # Common reference amplitude is not known; avoid hard-coded microvolt QC.
    prex=x[:b-a];postx=x[b-a:];base=np.median(prex,axis=0)
    def eegfeat(z):
        f,p=periodogram(z,fs=fs,axis=0,window="hann",detrend="linear")
        band=[]
        for lo,hi in ((8,14),(14,30),(30,60)):
            mask=(f>=lo)&(f<hi)
            band.append(np.log(np.mean(p[mask],axis=0)+1e-12) if mask.any() else np.zeros(z.shape[1]))
        return np.stack(band,axis=1)
    # ERP-like bins and spectral changes. We do not treat 150-ms spectra as
    # precise oscillation estimates. No data after the specified window.
    band_pre=eegfeat(prex[:,:5]);band_post=eegfeat(postx[:,:5])
    erp=np.stack([np.mean(q[:,:5]-base[:5],axis=0) for q in np.array_split(postx,3)],axis=1)
    # EEG feature family vectors contain electrode-local channels; high band
    # is a non-specific sensor artifact proxy and posterior is a comparison.
    central=np.column_stack((erp[:3],band_post[:3]-band_pre[:3])).ravel()
    frontal=np.column_stack((erp[3],band_post[3]-band_pre[3])).ravel()
    posterior=np.column_stack((erp[4],band_post[4]-band_pre[4])).ravel()
    prior=band_pre[:3].ravel()
    def nuisance(z):
        emg=z[:,5]-np.mean(z[:,5]);g=z[:,6];p=z[:,7]
        # First differences are movement proxies, not calibrated velocity.
        f,power=periodogram(emg,fs=fs,window="hann")
        return np.log1p([np.sqrt(np.mean(emg**2)),np.sqrt(np.mean(power[(f>=65)&(f<150)])),
                       np.sqrt(np.mean(np.diff(g)**2)),np.std(g),np.sqrt(np.mean(np.diff(p)**2)),np.std(p)])
    n0=nuisance(prex);n1=nuisance(postx)
    return {"central":central,"precentral":prior,"frontal":frontal,"posterior":posterior,
            "high":band_post[:3,2]-band_pre[:3,2],"emg":np.r_[n0[:2],n1[:2],n1[:2]-n0[:2]],
            "motion":np.r_[n0[2:],n1[2:],n1[2:]-n0[2:]]}

def cue_record(d,i,post=.15):
    e=d["evt"];cue=float(e["stopSig_times"][i]);last=float(e["lastRegular_tap_time"][i])
    if not .35<=cue-last<=1.1:return None
    t=np.asarray(e["taps_times"])
    # Same rule for both outcomes: do not include any observed pressure tap
    # during the feature window. This excludes fast failures and may bias.
    if np.any((t>=cue-.20)&(t<cue+post)):return None
    z=waveform(d["wvData"],cue,post=post)
    if z is not None:z["time"]=np.array([cue-last,cue])
    return z

def final_rows(d,i,anchor,early,label):
    a=waveform(d["wvData"],anchor,post=.15)
    b=waveform(d["wvData"],early,post=.15)
    if a is None or b is None:return None
    # Time relative to prior cue is intentionally only a nuisance probe.
    cue=float(d["evt"]["stopSig_times"][i])
    a["time"]=np.array([anchor-cue,anchor]);b["time"]=np.array([early-cue,early])
    return [(label,a),(0,b)]

def extract(path):
    verify(path);subjects={};inventory={}
    with zipfile.ZipFile(path) as z:
        members=sorted(z.namelist())
        if members!=[f"data/{i:02d}_SN.mat" for i in range(1,10)]:raise ValueError("unexpected bundle")
        for i,member in enumerate(members,1):
            with z.open(member) as f:
                # CRC checked on full read. Bytes held transiently only.
                from io import BytesIO
                d=loadmat(BytesIO(f.read()),simplify_cells=True)
            s=d["SSMT"];e=s["evt"];n=len(e["stopSig_times"])
            m={"scalp":all(c in s["wvData"] for c in EEG),"ssmt_cues":n,"ctmt_cues":0,"ctmt_overlap_suspected":False}
            inventory[str(i)]=m
            if not m["scalp"]:continue
            rows={"cue":[],"cue_short":[],"ctmt_cue":[],"planned":[],"final_compare":[]}
            good=valid_trials(e);m["ssmt_clean"]=int(good.sum())
            for j in np.flatnonzero(good):
                y=int(e["succes_Stop"][j])
                for post,key in ((.15,"cue"),(.10,"cue_short")):
                    r=cue_record(s,j,post)
                    if r is not None:rows[key].append((y,r))
                if y==1:
                    # Last completed tap preceding the stop cue. May not
                    # represent full motor arrest; comparison is retrospective.
                    t=float(e["lastRegular_tap_time"][j]);cue=float(e["stopSig_times"][j])
                    if cue-t>.20:
                        a=waveform(s["wvData"],t,post=.15)
                        if a is not None:
                            a["time"]=np.array([t-cue,t]);rows["final_compare"].append((1,a))
            if "CTMT" in d:
                c=d["CTMT"];ce=c["evt"];m["ctmt_cues"]=len(ce["stopSig_times"])
                dup=duplicate_timing(e["stopSig_times"],ce["stopSig_times"])
                m["ctmt_overlap_suspected"]=bool(dup)
                if not dup and all(k in c["wvData"] for k in EEG):
                    for j in np.flatnonzero(valid_trials(ce)):
                        r=cue_record(c,j,.15)
                        if r is not None:rows["ctmt_cue"].append((0,r))
                        term=planned_terminal(ce,j)
                        if term is None:continue
                        a,b=term
                        rr=final_rows(c,j,a,b,1)
                        if rr is not None:
                            rows["planned"].extend(rr);rows["final_compare"].append((0,rr[0][1]))
            subjects[i]=rows
            m.update({key:{"count":len(vals),"positive":sum(y for y,_ in vals)} for key,vals in rows.items()})
            print(i,m,flush=True)
    return subjects,inventory

def stack(rows):
    y=np.array([y for y,_ in rows])
    feats={k:np.stack([r[k] for _,r in rows]) for k in rows[0][1]}
    feats["nuisance"]=np.column_stack([feats["time"],feats["emg"],feats["motion"]])
    feats["movement_emg"]=np.column_stack([feats["emg"],feats["motion"]])
    return y,feats

def matched_pairs(y,scaled):
    a=np.flatnonzero(y==1);b=np.flatnonzero(y==0)
    if not len(a) or not len(b):return a[:0],b[:0],np.array([])
    cost=np.sqrt(np.mean((scaled[a,None,:]-scaled[None,b,:])**2,axis=-1))
    i,j=linear_sum_assignment(cost)
    return a[i],b[j],cost[i,j]

def evaluate(train,test):
    y,x=stack(train);assert len(np.unique(y))==2
    # Map central EEG onto nuisance features using fitting negatives only.
    # Train and held transforms use historical coefficients.
    residual=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x["nuisance"][y==0],x["central"][y==0])
    x["central_residual"]=x["central"]-residual.predict(x["nuisance"])
    clean=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x["movement_emg"][y==0],x["central"][y==0])
    x["central_residual_no_time"]=x["central"]-clean.predict(x["movement_emg"])
    models={k:make_pipeline(StandardScaler(),LogisticRegression(C=.3,class_weight="balanced",max_iter=1000)).fit(v,y) for k,v in x.items()}
    # Calibration-only feature scale and nuisance-distance cutoff. Fit pool
    # matching spans fitting subjects; held matching never crosses participants.
    # Retrospective selection using known outcomes, not a deployed classifier.
    scale=StandardScaler().fit(x["nuisance"][y==0])
    _,_,dist=matched_pairs(y,scale.transform(x["nuisance"]))
    cutoff=float(np.median(dist))
    results={}
    for i,rr in test.items():
        if not rr or len(set(y for y,_ in rr))!=2:continue
        yy,z=stack(rr);z["central_residual"]=z["central"]-residual.predict(z["nuisance"]);z["central_residual_no_time"]=z["central"]-clean.predict(z["movement_emg"])
        a,b,dd=matched_pairs(yy,scale.transform(z["nuisance"]));keep=dd<=cutoff
        scores={k:m.decision_function(z[k]) for k,m in models.items()}
        def ranking(q):
            delta=q[a[keep]]-q[b[keep]]
            return float(np.mean((delta>1e-9)+.5*(np.abs(delta)<=1e-9))) if len(delta) else None
        results[str(i)]={"count":len(yy),"positive":int(yy.sum()),"auc":{k:float(roc_auc_score(yy,q)) for k,q in scores.items()},
                         "matched_pairs":int(keep.sum()),"all_pairs":len(dd),"rank":{k:ranking(q) for k,q in scores.items()}}
    if not results:return None
    return {"train":len(y),"train_positive":int(y.sum()),"distance_cutoff":cutoff,"held":results,
            "macro_auc":{k:float(np.mean([v["auc"][k] for v in results.values()])) for k in models}}

def lopo(subjects,key):
    available={i:r[key] for i,r in subjects.items() if len(set(y for y,_ in r[key]))==2}
    results={}
    for i,rr in available.items():
        train=[x for j,r in available.items() if j!=i for x in r]
        if not train:continue
        a=evaluate(train,{i:rr})
        if a:results[str(i)]=a["held"][str(i)]
    return {"held":results,"macro_auc":{k:float(np.mean([v["auc"][k] for v in results.values()])) for k in next(iter(results.values()))["auc"]} if results else {}}

def run(path):
    s,inventory=extract(path)
    out={}
    for key in ("cue","cue_short"):
        out[key]=evaluate([a for i in FIT for a in s[i][key]],{i:s[i][key] for i in HELD})
    # Independent real planned endpoints; all available CTMT subjects, leave one out.
    for i,r in s.items():
        r["stop_vs_continue_cue"]=[(1,z) for y,z in r["cue"] if y==1]+r["ctmt_cue"]
    out["stop_vs_continue_cue"]=lopo(s,"stop_vs_continue_cue")
    out["planned"]=lopo(s,"planned")
    out["final_compare"]=lopo(s,"final_compare")
    return {"version":"9.8.0","source":"Fischer 2017 ORA private non-commercial research only","sha256":SHA,"inventory":inventory,"fit":FIT,"held":HELD,"results":out,
            "limits":"cue-triggered stopping not autonomous; final pressure tap not motor arrest; CTMT block/cue phase confounding; observational residualization; no physiological or operational admission"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();r=run(a.archive);a.output.write_text(json.dumps(r,indent=2)+"\n");print({k:v and v["macro_auc"] for k,v in r["results"].items()})
