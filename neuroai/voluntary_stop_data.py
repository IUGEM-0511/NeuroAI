"""SenseFOG public data audit: self-selected gait stop, NOT subjective consent.
No raw data in repo. Match same-session normal walking; only pre-marker windows.
"""
import argparse,csv,hashlib,json,re
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import periodogram
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score,roc_auc_score

FIT=("sub-01","sub-05","sub-09","sub-11","sub-13")
HELD=("sub-14","sub-15","sub-17","sub-19")
GROUPS={"central":("C3","Cz","C4","C1","C2","FCz","CPz"),
        "frontal":("FP1","FP2","F3","Fz","F4","AF3","AF4"),
        "posterior":("P3","Pz","P4","O1","Oz","O2"),
        "emg":("TA_L1","TA_L2","GA_L1","GA_L2","TA_R1","TA_R2","GA_R1","GA_R2")}
FS=1000
WINDOWS=((-1.25,-.25),(-2.25,-1.25)) # primary, earlier comparison
FAMILIES=("central","frontal","posterior","high_band","emg","time")
def digest(b,algo):
    if algo=="git":return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
    if algo.lower()=="sha256":return hashlib.sha256(b).hexdigest()
    raise ValueError("unknown hash")
def verified(root,manifest,path):
    entry=manifest[path];b=(root/path).read_bytes()
    if len(b)!=entry["size"] or digest(b,entry["checksum_algorithm"])!=entry["checksum"]:raise ValueError("source mismatch "+path)
    return b
def parse_author(text):
    # Only explicit assignments; never execute external MATLAB code.
    table={}
    for line in text.splitlines():
        line=line.split("%",1)[0].strip()
        m=re.fullmatch(r"subjectdata\.events_filt\.WalkWS\((\d+)\)\.(start|end|task)\s*=\s*(.+?);",line)
        if not m:continue
        idx,key,val=m.groups();rec=table.setdefault(int(idx),{})
        if key in rec:raise ValueError("duplicate event field")
        rec[key]=val.strip("'").replace(" ","_") if key=="task" else float(val)
    events=[]
    for idx,row in table.items():
        if set(row)!={"task","start","end"} or not np.isfinite([row["start"],row["end"]]).all() or not 0<=row["start"]<row["end"]:continue
        events.append((idx,row["task"],row["start"],row["end"]))
    m=re.search(r"^subjectdata\.signalpoint\.WalkWS\.EEG_signal\s*=\s*(\d+);",text,re.M)
    if not m:raise ValueError("no synchronization-stimulation offset")
    return sorted(events,key=lambda x:x[2]),int(m.group(1))/FS
def header(text):
    if not all(x in text for x in ("DataOrientation=MULTIPLEXED","NumberOfChannels=58","SamplingInterval=1000","BinaryFormat=INT_16")):raise ValueError("unexpected layout")
    channels=[]
    for line in text.splitlines():
        m=re.match(r"Ch(\d+)=(.*)",line)
        if m:
            i,values=m.groups();parts=values.split(",")
            if len(parts)<4 or int(i)!=len(channels)+1 or parts[3] not in ("µV","uV"):raise ValueError("header scale")
            channels.append((parts[0],float(parts[2])))
    if len(channels)!=58 or len({x[0] for x in channels})!=58 or not all(np.isfinite(x[1]) and x[1]>0 for x in channels):raise ValueError("channel count or gain")
    return channels
def marker(text):
    rows=list(csv.DictReader(text.splitlines(),delimiter="\t"))
    samples=[int(r["sample"]) for r in rows if r["trial_type"]=="Moblab" and r["value"]=="M  1"]
    if len(samples)!=2 or not 0<=samples[0]<samples[1] or any(abs(float(r["onset"])*FS-int(r["sample"]))>1.01 for r in rows if r["sample"]!="n/a"):
        raise ValueError("ambiguous IMU marker")
    return samples
def windows_ok(anchor,lower,upper):
    return anchor+WINDOWS[1][0]>=lower and anchor+WINDOWS[0][1]<=upper
def pair_candidates(events,lower,upper):
    stops=[];walk=[]
    for idx,kind,a,b in events:
        if kind=="Selected_stop" and b-a>=1.0 and a<=upper and windows_ok(a,lower,upper):
            # Exclude any earlier annotated stop or freeze overlapping the two
            # pre-marker windows, independent of EEG features.
            if not any(j!=idx and k!="Walk" and x<a-.25 and y>a-2.25 for j,k,x,y in events):stops.append((idx,a))
        if kind=="Walk":
            lo=max(a,lower)+2.25;hi=min(b,upper)+.25
            if lo<=hi:walk.append((idx,(lo+hi)/2))
    return stops,walk
def segment(raw,anchor,m1,channels,robust=False):
    scale=np.array([s for _,s in channels])
    mapping={n:i for i,(n,_) in enumerate(channels)}
    ix={k:[mapping[c] for c in names] for k,names in GROUPS.items()}
    scalp=sorted(set(sum([ix[k] for k in ("central","frontal","posterior")],[])))
    outf=[]
    for start,end in WINDOWS:
        s=m1+int(round((anchor+start)*FS));e=s+FS
        if s<0 or e>raw.shape[0]:return None
        integers=raw[s:e].astype(float);x=integers*scale
        x=x-np.median(x,axis=0)
        if robust:
            # Exploratory sensor-QC sensitivity: ignore individually unusable
            # leads, require >= half per group, aggregate robustly rather than
            # imputing missing lead identities. No outcome-dependent choices.
            ix_window={}
            for k,indices in ix.items():
                good=[i for i in indices if np.max(np.abs(integers[:,i]))<32767 and
                      np.std(x[:,i])>=.05 and (k=="emg" or np.max(np.abs(x[:,i]))<=500)]
                if len(good)<(len(indices)+1)//2:return None
                ix_window[k]=good
        else:
            if (np.any(np.abs(integers[:,scalp])>=32767) or np.any(np.max(np.abs(x[:,scalp]),axis=0)>500) or
                np.any(np.std(x[:,scalp],axis=0)<.05) or
                np.any(np.abs(integers[:,ix["emg"]])>=32767) or np.any(np.std(x[:,ix["emg"]],axis=0)<.05)):
                return None
            ix_window=ix
        f,p=periodogram(x,fs=FS,window="hann",axis=0,detrend="linear",scaling="density")
        def band(index,lo,hi):
            val=np.log(np.mean(p[(f>=lo)&(f<hi)][:,index],axis=0)+1e-10)
            return np.array([np.median(val),np.percentile(val,75)-np.percentile(val,25)]) if robust else val
        def eeg_group(k):
            return np.concatenate([band(ix_window[k],a,b) for a,b in ((4,8),(8,13),(13,20),(20,30))])
        outf.append({"central":eeg_group("central"),"frontal":eeg_group("frontal"),"posterior":eeg_group("posterior"),
            "high_band":band(ix_window["central"],35,45),
            "emg":np.concatenate([band(ix_window["emg"],20,45),band(ix_window["emg"],65,150)]),
            "time":np.array([anchor])})
    return {k:np.stack([x[k] for x in outf]) for k in FAMILIES}

def extract(root,out,robust=False):
    manifest={a["path"]:a for a in json.loads((root/"manifest.json").read_text())}
    author_tree=json.loads((root/"author_tree.json").read_text())
    entries={Path(a["path"]).name:a for a in author_tree["tree"] if a["path"].endswith("-datafile.m")}
    out.mkdir(parents=True,exist_ok=True);metadata={}
    for sid in FIT+HELD:
        ap=root/"author"/(sid+"-datafile.m");ab=ap.read_bytes()
        if digest(ab,"git")!=entries[ap.name]["sha"]:raise ValueError("author annotation hash")
        ev,stim=parse_author(ab.decode("utf-8",errors="strict"))
        pre=f"{sid}/eeg/{sid}_task-walkws"
        channels=header(verified(root,manifest,pre+"_eeg.vhdr").decode("utf-8"))
        marker_samples=marker(verified(root,manifest,pre+"_events.tsv").decode("utf-8"))
        check=verified(root,manifest,pre+"_channels.tsv").decode("utf-8")
        cr=list(csv.DictReader(check.splitlines(),delimiter="\t"))
        if [x[0] for x in channels]!=[x["name"] for x in cr]:raise ValueError("channel order mismatch")
        raw=np.frombuffer(verified(root,manifest,pre+"_eeg.eeg"),dtype="<i2").reshape(-1,58)
        m1,end=marker_samples
        if end>=raw.shape[0]:raise ValueError("marker outside source")
        lower=stim+3.;upper=(end-m1)/FS
        stops,walk=pair_candidates(ev,lower,upper)
        def valid(candidates):
            arr=[]
            for i,t in candidates:
                x=segment(raw,t,m1,channels,robust)
                if x is not None:arr.append((i,t,x))
            return arr
        s=valid(stops);w=valid(walk)
        if not s or not w:
            metadata[sid]={"stop_annotations":sum(k=="Selected_stop" and b-a>=1 for _,k,a,b in ev),"eligible_stop":len(stops),"eligible_walk":len(walk),"valid_stop":len(s),"valid_walk":len(w),"pairs":0,"m1":m1}
            continue
        si,wi=linear_sum_assignment(np.abs(np.array([a[1] for a in s])[:,None]-np.array([a[1] for a in w])[None,:]))
        z={k:np.stack([[s[i][2][k],w[j][2][k]] for i,j in zip(si,wi)]) for k in FAMILIES}
        z["event_ids"]=np.array([[s[i][0],w[j][0]] for i,j in zip(si,wi)])
        z["anchors"]=np.array([[s[i][1],w[j][1]] for i,j in zip(si,wi)])
        np.savez_compressed(out/(sid+".npz"),**z)
        metadata[sid]={"stop_annotations":sum(k=="Selected_stop" and b-a>=1 for _,k,a,b in ev),"eligible_stop":len(stops),"eligible_walk":len(walk),"valid_stop":len(s),"valid_walk":len(w),"pairs":len(si),"m1":m1,"source_bytes":raw.nbytes}
    receipt={"fit":FIT,"held":HELD,"author_commit":author_tree["sha"],"subjects":metadata,"windows":WINDOWS,"robust_qc_exploratory":robust}
    (out/"metadata.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return receipt

def assess(out,receipt):
    allrows={sid:dict(np.load(out/(sid+".npz"))) for sid in FIT+HELD if receipt["subjects"][sid]["pairs"]}
    fit=[s for s in FIT if s in allrows];held=[s for s in HELD if s in allrows]
    if len(fit)<2 or len(held)<2:raise ValueError("insufficient independent participants")
    def arrays(family,win,subjects):
        z=np.concatenate([allrows[s][family][:,:,win,:] if win>=0 else allrows[s][family][:,:,0,:]-allrows[s][family][:,:,1,:] for s in subjects])
        return z.reshape(-1,z.shape[-1]),np.tile([1,0],len(z))
    def model(family,win,perm=None):
        x,y=arrays(family,win,fit)
        if perm is not None:y=np.where(np.repeat(perm,2),1-y,y)
        return make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000)).fit(x,y)
    def score(m,family,win):
        per={}
        for s in held:
            x,y=arrays(family,win,[s]);prob=m.predict_proba(x)[:,1];pairs=prob.reshape(-1,2)
            ranking=np.mean((pairs[:,0]>pairs[:,1])+.5*(pairs[:,0]==pairs[:,1]))
            per[s]={"pairs":len(pairs),"rank":float(ranking),"auc":float(roc_auc_score(y,prob)),"balanced_accuracy":float(balanced_accuracy_score(y,prob>=.5))}
        return {"macro_rank":float(np.mean([v["rank"] for v in per.values()])),"macro_auc":float(np.mean([v["auc"] for v in per.values()])),"macro_balanced_accuracy":float(np.mean([v["balanced_accuracy"] for v in per.values()])),"per_subject":per}
    results={}
    for wi,name in enumerate(("primary_pre_stop","earlier_pre_stop")):
        results[name]={k:score(model(k,wi),k,wi) for k in FAMILIES}
    results["exploratory_within_event_delta"]={k:score(model(k,-1),k,-1) for k in FAMILIES}
    n=sum(receipt["subjects"][s]["pairs"] for s in fit)
    rng=np.random.default_rng(96016);obs=results["primary_pre_stop"]["central"]["macro_rank"]
    null=[score(model("central",0,rng.random(n)<.5),"central",0)["macro_rank"] for _ in range(200)]
    return {"receipt":receipt,"results":results,"central_pair_permutation_tail":(1+sum(x>=obs for x in null))/201,
        "permutation_null":null,"scope":"self-selected gait stop in PD, not subjective decision or authorization cancellation; no cross-date"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--features",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--robust-qc",action="store_true");args=p.parse_args()
    r=extract(args.root,args.features,args.robust_qc);print(r,flush=True);result=assess(args.features,r)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print({w:{k:v["macro_rank"] for k,v in a.items()} for w,a in result["results"].items()},flush=True);print(result["central_pair_permutation_tail"],flush=True)
