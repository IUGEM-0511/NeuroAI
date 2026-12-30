"""Independent public OSF b72mp Experiment 2 EEG/EMG audit.

STOP vs IGNORE (counterbalanced different colors) and same STOP cue success
vs failure; neither is a spontaneous cancellation or matched ordinary end.
Only aggregate results, no source files or individual signal features.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import periodogram
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import roc_auc_score
from .termination_validation import matched_pairs

CENTRAL=("C3","Cz","C4","FCz","CPz")
POSTERIOR=("O1","Oz","O2","POz")
FRONTAL=("Fz","F3","F4")
WINDOWS=(100,175,250)
IDS=(101,102,103,106,107,108)
def checked(path,manifest):
    x=manifest[path.name]
    if path.stat().st_size!=x["bytes"]:raise ValueError("wrong source length")
    with path.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
    if h!=x["sha256"]:raise ValueError("source hash mismatch")
    return h

def load_pair(root,i,manifest):
    base=f"Subjecct{i}_";out=[]
    for kind in ("EEG","EMG"):
        s=root/(base+kind+".set");f=root/(base+kind+".fdt")
        checked(s,manifest);checked(f,manifest)
        d=loadmat(s,simplify_cells=True)["EEG"]
        if d["trials"]!=1 or d["srate"]!=500 or Path(d["data"]).name!=f.name:
            raise ValueError("unexpected format")
        x=np.memmap(f,dtype="<f4",mode="r",shape=(int(d["pnts"]),int(d["nbchan"])))
        out.append((d,x))
    a,b=out
    if a[0]["pnts"]!=b[0]["pnts"]:raise ValueError("synchronization")
    for ea,eb in zip(a[0]["event"],b[0]["event"],strict=True):
        if ea["type"]!=eb["type"] or ea["latency"]!=eb["latency"]:raise ValueError("event disagreement")
    return a,b

def eeg_features(x,base):
    # For short windows, temporal bins and coarse power; not precise Mu/Beta.
    x=x-np.mean(base,axis=0)
    seg=np.stack([a.mean(axis=0) for a in np.array_split(x,3)])
    f,p=periodogram(x,fs=500,axis=0,window="hann",detrend="linear")
    band=[np.log(np.mean(p[(f>=lo)&(f<hi)],axis=0)+1e-12) for lo,hi in ((8,15),(15,30),(30,50)) if np.any((f>=lo)&(f<hi))]
    return np.vstack([seg,*band]).ravel()

def emg_feats(x,base):
    rms=lambda a:np.sqrt(np.mean((a-a.mean(axis=0))**2,axis=0))
    b=np.log(rms(base)+1e-9);a=np.log(rms(x)+1e-9)
    return np.r_[b,a,a-b]

def partial_offset(x,a):
    """Retrospective partial-burst offset proxy (not physical movement arrest).
    Window starts at signal; first 200-ms peak, then 60-ms quiet requirement.
    """
    if len(x)!=200 or len(a)!=100:return None
    z=np.sqrt(np.mean((x.reshape(-1,10)-x.reshape(-1,10).mean(axis=1,keepdims=True))**2,axis=1))
    b=np.sqrt(np.mean((a.reshape(-1,10)-a.reshape(-1,10).mean(axis=1,keepdims=True))**2,axis=1))
    baseline=float(np.quantile(b,.90));peak=int(np.argmax(z[:10]))
    if z[peak]<=2*baseline+1e-9:return None
    lim=baseline+.20*(z[peak]-baseline)
    for j in range(peak+1,len(z)-2):
        if np.all(z[j:j+3]<=lim):return 20*j
    return None

def extract(root,i,manifest):
    (a,eeg),(b,emg)=load_pair(root,i,manifest)
    labels=[x["labels"] for x in a["chanlocs"]]
    indices={k:[labels.index(c) for c in cs] for k,cs in (("central",CENTRAL),("posterior",POSTERIOR),("frontal",FRONTAL))}
    el=[x["labels"] for x in b["chanlocs"]];assert set(el)=={"EMG_LEFT","EMG_RIGHT"}
    ev=a["event"];bound=np.array([float(e["latency"])-1 for e in ev if e["type"]=="boundary"])
    groups={}
    for e in ev:
        if e["type"]=="boundary":continue
        n=e["nr"]
        if np.asarray(n).ndim!=0 or not np.isfinite(float(n)):continue
        groups.setdefault(int(n),[]).append(e)
    rows={str(w):[] for w in WINDOWS};counts={"successful_stop":0,"failed_stop":0,"ignore":0,"offset":{}}
    offsets={k:[] for k in ("successful_stop","failed_stop","ignore")}
    for n,es in groups.items():
        stim=[e for e in es if e["type"] in ("S 20","S 30")]
        go=[e for e in es if e["type"] in ("S  2","S  3")]
        responses=[e for e in es if e["type"]=="S100"]
        if len(stim)!=1 or len(go)!=1:continue
        s=stim[0];g=go[0];lat=round(float(s["latency"])-1);g0=round(float(g["latency"])-1)
        if int(s["STOP"])==1 and s["type"]=="S 20":
            if int(s["resp"])==0 and int(s["ACC"])==50:label="successful_stop"
            elif int(s["resp"])!=0 and int(s["ACC"])==41:label="failed_stop"
            else:continue
        elif int(s["IGNORE"])==1 and s["type"]=="S 30" and int(s["ACC"])==1:label="ignore"
        else:continue
        if not 0<=g0<lat or lat-100<0 or lat+200>=len(eeg):continue
        if np.any((bound>=lat-100)&(bound<lat+200)):continue
        response=min([float(r["latency"])-1 for r in responses],default=float("inf"))
        counts[label]+=1
        side=int(s["arrow"]);assert side in (1,2)
        ix=el.index("EMG_LEFT" if side==1 else "EMG_RIGHT")
        # Cross-check class label used for EEG; EMG activity is independent.
        # No kinematic sensor here. True cancellation is not inferred from EMG.
        off=partial_offset(np.asarray(emg[lat:lat+200,ix],float),np.asarray(emg[lat-100:lat,ix],float))
        if off is not None:offsets[label].append(off)
        for ms in WINDOWS:
            end=lat+round(ms*.5)
            if response<=end:continue # avoid actual keypress in evidence window
            pre=np.asarray(eeg[lat-100:lat],float);post=np.asarray(eeg[lat:end],float)
            ep=np.asarray(emg[lat-100:lat],float);ec=np.asarray(emg[lat:end],float)
            if not all(np.isfinite(z).all() for z in (pre,post,ep,ec)):continue
            x={k:eeg_features(post[:,v],pre[:,v]) for k,v in indices.items()}
            x["precentral"]=eeg_features(pre[:,indices["central"]],pre[:,indices["central"]])
            x["emg"]=emg_feats(ec,ep);x["time"]=np.array([lat-g0,n,lat/500,side],float)
            rows[str(ms)].append((label,x))
    counts["offset"]={k:{"n":len(v),"median_ms":float(np.median(v)) if v else None} for k,v in offsets.items()}
    counts["usable"]={k:{l:sum(a==l for a,_ in v) for l in offsets} for k,v in rows.items()}
    return rows,counts

def stack(rows,neg):
    x={k:np.stack([z[k] for l,z in rows if l in ("successful_stop",neg)]) for k in rows[0][1]}
    y=np.array([int(l=="successful_stop") for l,z in rows if l in ("successful_stop",neg)])
    return y,x
def evaluate(people,ms,neg):
    results={}
    for i,rr in people.items():
        y,x=stack([r for j,p in people.items() if j!=i for r in p[str(ms)]],neg)
        yy,z=stack(rr[str(ms)],neg)
        if len(set(yy))<2 or len(set(y))<2:continue
        # Cross-subject fit; never supply time or outcome to prediction of
        # physiological nuisance. Residual fitted on training negatives only.
        m=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x["emg"][y==0],x["central"][y==0])
        x["residual"]=x["central"]-m.predict(x["emg"])
        z["residual"]=z["central"]-m.predict(z["emg"])
        models={k:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=1000,class_weight="balanced")).fit(a,y) for k,a in x.items()}
        score={k:m.decision_function(z[k]) for k,m in models.items()}
        # Match using predeclared timing, arrow and EMG *only for retrospective
        # diagnostic selection*, never feed those into the neural residual.
        a=np.column_stack((x["time"],x["emg"]));b=np.column_stack((z["time"],z["emg"]))
        scaler=StandardScaler().fit(a[y==0]);_,_,dd=matched_pairs(y,scaler.transform(a))
        l,r,d=matched_pairs(yy,scaler.transform(b));keep=d<=np.median(dd)
        results[str(i)]={"n":len(yy),"positive":int(yy.sum()),"train":len(y),
            "auc":{k:float(roc_auc_score(yy,s)) for k,s in score.items()},
            "matched":int(keep.sum()),"rank":{k:float(np.mean((s[l[keep]]>s[r[keep]])+.5*(s[l[keep]]==s[r[keep]]))) if keep.any() else None for k,s in score.items()}}
    return {"held":results,"macro_auc":{k:float(np.mean([a["auc"][k] for a in results.values()])) for k in next(iter(results.values()))["auc"]} if results else {}}

def run(root,ids):
    manifest=json.loads((root/"manifest.json").read_text());people={};inventory={}
    for i in ids:
        people[i],inventory[str(i)]=extract(root,i,manifest);print(i,inventory[str(i)],flush=True)
    return {"version":"9.9.0","source":"OSF b72mp Experiment 2","source_url":"https://osf.io/b72mp/",
        "ids":ids,"inventory":inventory,"results":{str(ms):{neg:evaluate(people,ms,neg) for neg in ("failed_stop","ignore")} for ms in WINDOWS},
        "limits":"Externally triggered STOP vs different-color IGNORE and same STOP cue outcomes; not autonomy or normal movement termination; no kinematics; preprocessing may be noncausal; no admission", "operational_admission":False}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--ids",type=int,nargs="+",default=IDS)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args();r=run(a.root,a.ids);a.output.write_text(json.dumps(r,indent=2)+"\n")
