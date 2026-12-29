"""Thapa2025 public derivative EEG: paired within-trial phase proxies only.

The pinned EDF exports contain scalp EEG, not accelerometry or voluntary
cancellation markers. Marker-relative time is a confound, not authorization.
Source: Thapa, Boggess & Bae (2025), doi:10.1038/s41597-025-06039-9;
NEMAR nm000324/v1.0.0 CC-BY-4.0, doi:10.82901/nemar.nm000324.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.signal import detrend
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score

FS=250
FIT=(1,2,3);HELD=(4,5,6)
CENTRAL=("FC1","C3","CP1","FC2","C4","CP2")
FRONTAL=("Fp1","Fp2","F3","F4","Fz")
POSTERIOR=("O1","Oz","O2","P3","P4","Pz")
CH= CENTRAL+FRONTAL+POSTERIOR
BANDS=((8,13),(13,20),(20,30),(35,45))
# Windows are fixed prior to any evaluation; no inferred physical stop.
PHASE=((.25,.75),(2.75,3.25))
PRE=((-2.75,-2.25),(-.75,-.25))

def verify(path,record):
    b=Path(path).read_bytes()
    if len(b)!=record["size"]:raise ValueError("source size mismatch")
    a=record["checksum_algorithm"].lower()
    if a=="git":h=hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
    elif a=="sha256":h=hashlib.sha256(b).hexdigest()
    else:raise ValueError("unsupported checksum")
    if h!=record["checksum"]:raise ValueError("source hash mismatch")
    return b

def read_edf(b):
    """Strict subset of EDF+C 1-s records, 250 Hz data and annotations."""
    if len(b)<256:raise ValueError("truncated EDF")
    h=b[:256];n=int(h[252:256]);nr=int(h[236:244]);dt=float(h[244:252]);size=int(h[184:192])
    if not 1<=n<=64 or not 1<=nr<=100000 or dt!=1 or size!=256*(n+1) or not h[192:236].startswith(b"EDF+C"):
        raise ValueError("unsupported EDF layout")
    off=256;fields={}
    for key,w in (("label",16),("transducer",80),("unit",8),("pmin",8),("pmax",8),("dmin",8),("dmax",8),("prefilter",80),("samples",8),("reserved",32)):
        fields[key]=[b[off+i*w:off+(i+1)*w].decode("ascii").strip() for i in range(n)]
        off+=n*w
    counts=np.array(fields["samples"],int)
    if off!=size or np.any(counts<=0) or size+2*nr*int(counts.sum())!=len(b):raise ValueError("record length")
    labels=fields["label"]
    if len(set(labels))!=n or any(c not in labels for c in CH):raise ValueError("channel identity")
    # No raw audio/accelerometer channels are assumed from the source README.
    rec=np.frombuffer(b,dtype="<i2",offset=size).reshape(nr,int(counts.sum()))
    starts=np.r_[0,np.cumsum(counts)]
    data=[]
    for c in CH:
        i=labels.index(c)
        if counts[i]!=FS or fields["unit"][i]!="uV":raise ValueError("unsupported EEG units/rate")
        d0,d1=float(fields["dmin"][i]),float(fields["dmax"][i])
        p0,p1=float(fields["pmin"][i]),float(fields["pmax"][i])
        if not np.isfinite([d0,d1,p0,p1]).all() or d1<=d0 or p1<=p0:raise ValueError("calibration")
        x=rec[:,starts[i]:starts[i+1]].reshape(-1).astype(float)
        y=(x-d0)*(p1-p0)/(d1-d0)+p0
        y[(x<=d0)|(x>=d1)]=np.nan  # exclude saturation in the window
        data.append(y)
    return np.stack(data),labels

def window(x,anchor,offset):
    a=anchor+math.floor(offset[0]*FS);b=a+round((offset[1]-offset[0])*FS)
    if a<0 or b>x.shape[1] or b-a!=125:return None
    w=x[:,a:b]
    # Fixed channel and whole-pair quality gate. Not an online artifact proof.
    if not np.isfinite(w).all():return None
    # Original recording has no high-pass and channel DC offsets of several
    # millivolts. Screen deviations around each local median, not raw DC.
    w=w-np.median(w,axis=1,keepdims=True)
    if np.max(np.abs(w))>200 or np.min(np.std(w,axis=1))<.5:return None
    z=detrend(w,axis=1)*np.hanning(w.shape[1])
    f=np.fft.rfftfreq(w.shape[1],1/FS);power=np.abs(np.fft.rfft(z,axis=1))**2
    return np.stack([np.log(np.mean(power[:,(f>=lo)&(f<hi)],axis=1)+1e-12) for lo,hi in BANDS],axis=1)

def selection(manifest):
    rows=[]
    for p in FIT+HELD:
        for ses,n in ((0,2),(1,1 if p in HELD else 0)):
            files=sorted([m for m in manifest if m["path"].startswith(f"sub-{p}/ses-{ses}/") and m["path"].endswith("_eeg.edf")],key=lambda m:m["path"])
            if len(files)<n:raise ValueError("missing preregistered run")
            rows.extend((p,ses,f) for f in files[:n])
    return rows

def extract(root,manifest_path,out):
    manifest=json.loads(Path(manifest_path).read_text());by={a["path"]:a for a in manifest}
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    desc=json.loads(verify(root/"dataset_description.json",by["dataset_description.json"]))
    if desc["License"]!="CC-BY-4.0":raise ValueError("unexpected source license")
    meta=[];data={}
    for p,ses,edf in selection(manifest):
        prefix=edf["path"][:-len("_eeg.edf")]
        try:
            x,labels=read_edf(verify(root/edf["path"],edf))
            ch=list(csv.DictReader(verify(root/(prefix+"_channels.tsv"),by[prefix+"_channels.tsv"]).decode().splitlines(),delimiter="\t"))
            if any(not any(r["name"]==c and r["type"]=="EEG" and r["status"]=="good" and float(r["sampling_frequency"])==FS for r in ch) for c in CH):
                raise ValueError("bad channel metadata")
            events=list(csv.DictReader(verify(root/(prefix+"_events.tsv"),by[prefix+"_events.tsv"]).decode().splitlines(),delimiter="\t"))
            # Do not assume the fixed 4-s derivative duration equals real cessation.
            record=dict(person=p,session=ses,path=edf["path"],events=len(events),phase_pairs=0,pre_pairs=0,
                        eeg_channels=len(ch),edf_bytes=edf["size"],accelerometer_present=any(r["type"] in ("ACCEL","ACC") for r in ch))
            key=(p,ses)
            if key not in data:data[key]={"phase":[],"pre":[]}
            last=-1
            for event in events:
                a=int(event["sample"]);onset=float(event["onset"]);v=int(event["value"])
                if not np.isfinite(onset) or abs(a-onset*FS)>1 or a<=last or v not in (1,2,3,4) or event["trial_type"]!=f"Tgt{v}":
                    raise ValueError("invalid event")
                last=a
                for name,offsets in (("phase",PHASE),("pre",PRE)):
                    w=[window(x,a,o) for o in offsets]
                    if any(z is None for z in w):continue
                    data[key][name].append(np.stack(w))
                    record[name+"_pairs"]+=1
            meta.append(record)
        except Exception as e:
            raise ValueError(f"{edf['path']}: {e}") from e
    for (p,ses),d in data.items():
        np.savez_compressed(out/f"sub-{p}_ses-{ses}.npz",**{k:np.asarray(v,float).reshape(-1,2,len(CH),4) for k,v in d.items()})
    summary=dict(source="NEMAR nm000324/v1.0.0",license="CC-BY-4.0",citation="Thapa, Boggess & Bae (2025), doi:10.1038/s41597-025-06039-9; NEMAR doi:10.82901/nemar.nm000324",
        scope="scalp EEG exported marker-relative phase contrast; no physical motion offset, accelerometer or actual autonomous cancel label in downloaded EDFs",
        fit=list(FIT),held=list(HELD),runs=meta,events=sum(r["events"] for r in meta),
        phase_pairs=sum(r["phase_pairs"] for r in meta),pre_pairs=sum(r["pre_pairs"] for r in meta))
    (out/"metadata.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary

def features(x,family):
    if family=="central":return x[:,:,:len(CENTRAL),:3].reshape(len(x),2,len(CENTRAL)*3)
    if family=="spatial":return (x[:,:,:3,:3]-x[:,:,3:6,:3]).reshape(len(x),2,9)
    if family=="frontal":return x[:,:,len(CENTRAL):len(CENTRAL)+len(FRONTAL),:3].reshape(len(x),2,len(FRONTAL)*3)
    if family=="posterior":return x[:,:,-len(POSTERIOR):,:3].reshape(len(x),2,len(POSTERIOR)*3)
    if family=="high_band":return x[:,:,:,3]
    raise ValueError(family)

def evaluate(root):
    root=Path(root);meta=json.loads((root/"metadata.json").read_text());arrays={}
    for p in FIT+HELD:
        for ses in (0,1) if p in HELD else (0,):
            with np.load(root/f"sub-{p}_ses-{ses}.npz",allow_pickle=False) as z:
                arrays[p,ses]={k:z[k] for k in ("phase","pre")}
    result={}
    for task in ("phase","pre"):
        result[task]={}
        for family in ("central","spatial","frontal","posterior","high_band"):
            def fit(rng=None):
                xs=[];ys=[];ws=[]
                for p in FIT:
                    a=features(arrays[p,0][task],family)
                    if len(a)<2:raise ValueError("insufficient fit pairs")
                    y=np.tile([1,0],(len(a),1))
                    if rng is not None:y[rng.integers(0,2,len(a)).astype(bool)]=[0,1]
                    xs.append(a.reshape(len(a)*2,-1));ys.append(y.ravel());ws.append(np.ones(len(a)*2)/(len(a)*2))
                x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws)*len(y)/len(FIT)
                scale=StandardScaler().fit(x,sample_weight=w);clf=LogisticRegression(C=1,max_iter=1000).fit(scale.transform(x),y,sample_weight=w)
                return lambda v:clf.decision_function(scale.transform(v))
            def score(model,p,ses):
                a=features(arrays[p,ses][task],family)
                if not len(a):return dict(pairs=0,rank=None,auc=None,balanced_accuracy=None)
                s=model(a.reshape(len(a)*2,-1)).reshape(len(a),2)
                d=s[:,0]-s[:,1];y=np.tile([1,0],len(a))
                return dict(pairs=len(a),rank=float(np.mean((d>0)+.5*(d==0))),auc=float(roc_auc_score(y,s.ravel())),
                            balanced_accuracy=float(balanced_accuracy_score(y,s.ravel()>=0)))
            model=fit()
            scores={str(ses):{str(p):score(model,p,ses) for p in HELD} for ses in (0,1)}
            macro={ses:float(np.mean([a["rank"] for a in rows.values() if a["rank"] is not None])) for ses,rows in scores.items()}
            d=dict(scores=scores,macro_rank=macro)
            if task=="phase" and family=="central":
                # Frozen, training-only label permutation; descriptive small cohort.
                rng=np.random.default_rng(9533);null=[]
                for _ in range(200):
                    pred=fit(rng)
                    null.append(float(np.mean([score(pred,p,1)["rank"] for p in HELD])))
                d["fit_pair_permutation"]=dict(n=200,seed=9533,median=float(np.median(null)),upper_tail=(1+sum(x>=macro["1"] for x in null))/201)
            result[task][family]=d
    return dict(metadata=meta,models=result,operational_admission=False,
        warning="phase is determined by marker-relative time; no independent behavioral stop/cancel target or causal authorization inference")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path);p.add_argument("--manifest",type=Path)
    p.add_argument("--features",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.root is not None:extract(a.root,a.manifest,a.features)
    r=evaluate(a.features);a.output.write_text(json.dumps(r,indent=2)+"\n")
    print({k:{f:v["macro_rank"] for f,v in models.items()} for k,models in r["models"].items()},flush=True)
