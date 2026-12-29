"""Offline SenseFOG stop-versus-walk audit. No authorization inference.

Time-bracketed controls and motion/EMG residualization are sensitivity analyses,
not proof of causal neural specificity. Walk annotation ends are not verified
normal motion termination. The new subject uses author-aligned, cleaned data.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .voluntary_stop_data import (FIT,HELD,FS,WINDOWS,FAMILIES,verified,digest,parse_author,header,marker,segment,pair_candidates)
NEW=("sub-10",)
SENSORS=("SI-001683","SI-001710","SI-001726")

def bracket(stops,controls,max_gap=60):
    """Greedy chronological unique before/after walk interval controls."""
    used=set(); rows=[]
    for i,t,_ in sorted(stops,key=lambda x:x[1]):
        before=[a for a in controls if a[0] not in used and 0<t-a[1]<=max_gap]
        after=[a for a in controls if a[0] not in used and 0<a[1]-t<=max_gap]
        if not before or not after:continue
        a=max(before,key=lambda x:x[1]);b=min(after,key=lambda x:x[1])
        if a[0]==b[0]:continue
        rows.append((i,a[0],b[0]));used.update((a[0],b[0]))
    return rows

def motion_features(sensors,anchor):
    windows=[]
    for lo,hi in WINDOWS:
        data=[]
        for t,g,a,hz in sensors:
            left=anchor+lo;right=anchor+hi
            i,j=np.searchsorted(t,[left,right]);tt=t[i:j]
            if (len(tt)<.95*hz or len(tt)>1.05*hz or np.any(np.diff(tt)<=0) or
                np.max(np.abs(tt-tt[0]-np.arange(len(tt))/hz))>.05 or
                abs(tt[0]-left)>.05 or abs(tt[-1]-right)>.05):return None
            gg=g[i:j];aa=a[i:j]
            if not np.isfinite(gg).all() or not np.isfinite(aa).all():return None
            data.extend([np.log1p(np.sqrt(np.mean(np.sum(gg**2,axis=1)))),
                         np.log1p(np.sqrt(np.mean(np.sum((aa-aa.mean(axis=0))**2,axis=1))))])
        windows.append(data)
    return np.array(windows)

def extract(root,out):
    import h5py
    manifest={a["path"]:a for a in json.loads((root/"manifest.json").read_text())}
    author=json.loads((root/"author_tree.json").read_text())
    byname={Path(a["path"]).name:a for a in author["tree"] if a["path"].endswith("-datafile.m")}
    meta={};out.mkdir(parents=True,exist_ok=True)
    for sid in FIT+HELD+NEW:
        ab=(root/"author"/(sid+"-datafile.m")).read_bytes()
        if digest(ab,"git")!=byname[sid+"-datafile.m"]["sha"]:raise ValueError("annotation hash")
        st=ab.decode();ev,stim=parse_author(st)
        source=f"sourcedata/SenseFOG-main/{sid}/ses-walkws/"
        shift=0
        if sid in NEW:
            import io
            d=loadmat(io.BytesIO(verified(root,manifest,source+f"eeg/{sid}-ses-walkws_eegalg.mat")),simplify_cells=True)["EEG_File"]
            g=loadmat(io.BytesIO(verified(root,manifest,source+f"motion/{sid}-ses-walkws_gaitalg.mat")),simplify_cells=True)["IMU_data"]
            hdr=d["vhdr"]
            if d["fs_eeg"]!=FS or set(hdr["chanunit"])!={"uV"}:raise ValueError("MAT units")
            names=list(hdr["label"]);raw=d["EEG_signal"].T/0.1
            channels=list(zip(names,[.1]*len(names)));m1=0
            lag=int(re.search(r"^subjectdata\.signalpoint\.WalkWS\.LFP_signal\s*=\s*(\d+);",st,re.M).group(1))
            shift=(round(stim*FS)-lag-1)/FS
            if shift<0:raise ValueError("unsupported alignment")
            markers=[m["sample"] for m in d["vmrk"] if m["value"]=="M  1"]
            t=g["imutime"]-.001
            if len(markers)!=2 or not np.allclose(g["eegtime"],g["imutime"]) or not np.allclose(d["EEG_time"],(np.arange(len(raw))+1)/FS):raise ValueError("MAT timing")
            upper=min((markers[1]-markers[0])/FS,len(t)/FS+shift,len(raw)/FS+shift)
            sensors=[(t+shift,gg["Sensor"],aa["Sensor"],FS) for gg,aa in zip(g["interp_gyroscope"],g["interp_accelerometer"])]
            provenance="author_aligned_ECG_cleaned"
        else:
            pre=f"{sid}/eeg/{sid}_task-walkws"
            channels=header(verified(root,manifest,pre+"_eeg.vhdr").decode())
            m1,end=marker(verified(root,manifest,pre+"_events.tsv").decode())
            raw=np.frombuffer(verified(root,manifest,pre+"_eeg.eeg"),dtype="<i2").reshape(-1,58)
            upper=(end-m1)/FS
            import io
            sensors=[]
            with h5py.File(io.BytesIO(verified(root,manifest,source+f"motion/{sid}-ses-walkws.h5")),"r") as f:
                for name in SENSORS:
                    h=f[name];tt=h["Time"][:].astype(float);tt=(tt-tt[0])/1e6
                    if abs(tt[-1]-upper)>.5:raise ValueError("IMU duration mismatch")
                    sensors.append((tt,h["Calibrated/Gyroscopes"][:],h["Calibrated/Accelerometers"][:],128))
            provenance="verified_raw_EEG_H5"
        lower=stim+3
        stops,_=pair_candidates(ev,lower,upper)
        # Near annotated walking interval end, still wholly pre-end and inside
        # walking. This is a hard-negative proxy, not a true cessation label.
        walk=[(i,min(b,upper)) for i,k,a,b in ev if k=="Walk" and min(b,upper)-max(a,lower)>=2.25]
        def valid(candidates):
            rows=[]
            for i,t in candidates:
                z=segment(raw,t-shift,m1,channels,True)
                m=motion_features(sensors,t)
                if z is not None and m is not None:
                    z["time"]=np.full((2,1),t);z["imu"]=m;rows.append((i,t,z))
            return rows
        s,w=valid(stops),valid(walk)
        br=bracket(s,w);lookup={i:(t,z) for i,t,z in s+w}
        # Also keep nearest unique pairs, wider coverage; not exact time-balanced.
        from scipy.optimize import linear_sum_assignment
        if s and w:
            si,wi=linear_sum_assignment(np.abs(np.array([x[1] for x in s])[:,None]-np.array([x[1] for x in w])[None,:]))
            pairs=[(s[i][0],w[j][0]) for i,j in zip(si,wi) if abs(s[i][1]-w[j][1])<=60]
        else:pairs=[]
        for label,rows in (("bracket",br),("pair",pairs)):
            if rows:
                z={k:np.stack([[lookup[i][1][k] for i in row] for row in rows]) for k in FAMILIES+("imu",)}
                z.update(event_ids=np.array(rows),anchors=np.array([[lookup[i][0] for i in row] for row in rows]))
                np.savez_compressed(out/f"{sid}-{label}.npz",**z)
        meta[sid]={"provenance":provenance,"eligible_stops":len(stops),"eligible_walk_end":len(walk),
                   "valid_stops":len(s),"valid_walk":len(w),"bracket":len(br),"pair":len(pairs),"shift_seconds":shift}
        print(sid,meta[sid],flush=True)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta

def weights(anchors):
    if anchors.shape[1]==2:return np.ones_like(anchors)
    t,a,b=anchors.T;w=(b-t)/(b-a)
    if not np.all((w>0)&(w<1)):raise ValueError("invalid chronological bracket")
    return np.stack([np.ones_like(w),w,1-w],axis=1)

def features(z):
    def flatten(k):
        v=z[k];return v.reshape(-1,2,v.shape[-1])
    c=flatten("central");m=flatten("imu");e=flatten("emg")
    n=np.column_stack([flatten("time")[:,0],m[:,0],m[:,0]-m[:,1],e[:,0],e[:,0]-e[:,1]])
    return {"central":c[:,0],"central_delta":c[:,0]-c[:,1],"time":n[:,:1],
            "imu":np.column_stack([m[:,0],m[:,0]-m[:,1]]),
            "emg":np.column_stack([e[:,0],e[:,0]-e[:,1]]),"nuisance":n,
            "frontal":flatten("frontal")[:,0],"posterior":flatten("posterior")[:,0],
            "high_band":flatten("high_band")[:,0]}

def assess(out,meta):
    results={}
    for mode in ("bracket","pair"):
        data={s:dict(np.load(out/f"{s}-{mode}.npz")) for s in FIT+HELD+NEW if meta[s][mode]}
        train=[data[s] for s in FIT if s in data]
        if len(train)<2:continue
        def label(z):
            n,k=z["anchors"].shape
            return np.tile([1]+[0]*(k-1),n)
        y=np.concatenate([label(z) for z in train]);w=np.concatenate([weights(z["anchors"]).ravel() for z in train])
        x={k:np.concatenate([features(z)[k] for z in train]) for k in features(train[0])}
        # Fit nuisance mapping on historical walking controls only. No target
        # subject fitting, no positive-stop outcome in nuisance regression.
        residual={k:make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x["nuisance"][y==0],x[k][y==0]) for k in ("central","central_delta")}
        def expanded(v):
            v=dict(v)
            for k,m in residual.items():v[k+"_residual"]=v[k]-m.predict(v["nuisance"])
            return v
        x=expanded(x);models={k:make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(v,y,logisticregression__sample_weight=w) for k,v in x.items()}
        per={}
        for s,z in data.items():
            if s in FIT:continue
            v=expanded(features(z));n,k=z["anchors"].shape;ww=weights(z["anchors"])
            per[s]={"n":n,"mean_gap":float(np.mean(np.abs(z["anchors"][:,1:]-z["anchors"][:,:1]))),"models":{}}
            for name,m in models.items():
                a=m.decision_function(v[name]).reshape(n,k);contrast=a[:,0]-np.sum(a[:,1:]*ww[:,1:],axis=1)
                # tolerance protects exact linear-time cancellation from floating error
                rank=lambda q:float(np.mean((q>1e-9)+.5*(np.abs(q)<=1e-9)))
                per[s]["models"][name]={"contrast_rank":rank(contrast),"actual_pair_rank":rank(a[:,:1]-a[:,1:])}
        macro={}
        for group,ids in (("historical_held",HELD),("new_subject",NEW)):
            sel=[per[s] for s in ids if s in per]
            if sel:macro[group]={k:float(np.mean([a["models"][k]["contrast_rank"] for a in sel])) for k in models}
        results[mode]={"fit_subjects":[s for s in FIT if s in data],"fit_sets":sum(len(z["anchors"]) for z in train),"per_subject":per,"macro_contrast_rank":macro}
    return {"version":"9.7.0","subjects":meta,"results":results,"scope":"self-selected gait stops vs walking-end proxies; no consent or causal inference; reused historical held subjects exploratory; new subject cleaned modality differs"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--features",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=assess(a.features,extract(a.root,a.features));a.output.write_text(json.dumps(r,indent=2)+"\n");print({k:v["macro_contrast_rank"] for k,v in r["results"].items()})
