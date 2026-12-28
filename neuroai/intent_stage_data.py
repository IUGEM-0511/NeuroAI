"""Source-pinned, event-grounded preparation/execution diagnostic data.

No source provides a ground-truth user's command desire. Never equate a
physical response, cue, or imagery instruction with authorization to act.
"""
import argparse,csv,json,shutil,tempfile,time
from urllib.error import HTTPError,URLError
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import independent_intent_data as dd, temporal_data as old, physio_trajectory_data as td
from .spatial_ocular_benchmark import sha_file
ROOT=Path("data/stages_v82")
VERSIONS={"gonogo":"on003690/v1.0.0","wairagkar":"nm000141/v1.0.2","moving":"nm000293/v1.0.0"}
FIT={"gonogo":(10,11,12,13),"wairagkar":tuple(range(1,8)),"moving":(1,2,3,4)}
HELD={"gonogo":(14,15,16,17),"wairagkar":tuple(range(8,15)),"moving":(6,7,8,10,11)}
SOURCE_EXCLUSIONS={"moving:5":"original EDF trigger sequence failed strict marker identity before scoring; excluded, not replaced","moving:9":"original EDF trigger sequence failed strict 8 x 17 marker identity before scoring; excluded, not replaced"}

def tasks(source):
    return [(p,r) for p in (*FIT[source],*HELD[source]) for r in ((1,2) if source=="gonogo" else (0,))]

def transfer(row,version,root,name=None):
    expected="https://data.nemar.org/"+version+"/"+row["path"]
    if row["bytes_url"]!=expected:raise ValueError("unpinned URL")
    path=root/(name or Path(row["path"]).name)
    for attempt in range(4):
        try:
            with urlopen(expected,timeout=150) as a,path.open("wb") as b:shutil.copyfileobj(a,b)
            sha_file(path,row);return path
        except (HTTPError,URLError,TimeoutError) as exc:
            if attempt==3 or isinstance(exc,HTTPError) and exc.code not in (429,500,502,503,504):raise
            time.sleep(2**attempt)
    raise RuntimeError("transfer exhausted")

def fetch(mapping,stem,suffix,version,root):
    f={};c={}
    for k in suffix:
        row=mapping[stem+k];f[k]=transfer(row,version,root);c[row["path"]]=row["checksum"]
    return f,c

def read_tsv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f,delimiter="\t"))

def clock(rows,fs,n):
    a=np.array([int(r["sample"]) for r in rows]);o=np.array([float(r["onset"]) for r in rows])
    if not np.isfinite(o).all() or np.any(np.abs(o*fs-a)>1.1) or np.any(a<0) or np.any(a>=n) or np.any(np.diff(a)<0):raise ValueError("native event clock")
    return a

def go_trials(rows,n,fs=500):
    a=clock(rows,fs,n);k=np.array([r["trial_type"] for r in rows]);v=np.array([str(r["value"]) for r in rows])
    code={"cue":{"1"},"go":{"2"},"no-go":{"4"},"button press":{"5"},"error of commission":{"6"},"error feedback tone":{"3","7","11"},"task start":{"9"},"task end":{"10"}}
    if any(x not in code or y not in code[x] for x,y in zip(k,v)):raise ValueError("unknown event code")
    cues=np.flatnonzero(k=="cue");ends=np.flatnonzero(k=="task end")
    if len(cues)!=60 or len(ends)!=1 or ends[0]<=cues[-1]:raise ValueError("expected 60 cues and end")
    out=[]
    for j,i in enumerate(cues):
        e=cues[j+1] if j+1<len(cues) else ends[0]
        sub=k[i+1:e];on=a[i];next_on=a[e]
        q=np.flatnonzero(np.isin(sub,["go","no-go"]))+i+1
        if len(q)>1:continue
        if on-fs<(a[cues[j-1]]+4*fs if j else 0) or on-fs<0:continue
        # Precue, fixed cue+0.25s anticipation interval, target-aligned 1s.
        # Cue-only has no target: use a separately identified fixed +2s control.
        prep=on+fs//4
        if not len(q):
            if len(sub) or on+3*fs>next_on:continue
            out.append((j,"cue_only",on-fs,prep,on+2*fs,-1,-1));continue
        t=q[0];delay=a[t]-on
        if delay<fs*1.25 or delay>fs*3.5 or prep+fs>a[t] or a[t]+fs>next_on:continue
        resp=np.flatnonzero(sub=="button press")+i+1
        if "error of commission" in sub or "error feedback tone" in sub:continue
        if k[t]=="go":
            if len(resp)!=1 or not a[t]<a[resp[0]]<a[t]+fs:continue
            label="go";button=a[resp[0]]
        else:
            if len(resp):continue
            label="nogo";button=-1
        out.append((j,label,on-fs,prep,a[t],button,delay))
    if not out or len(set(x[1] for x in out))!=3:raise ValueError("no eligible go/nogo/cue-only")
    return out

def physical(ch,fs,require_status=True):
    names={r["name"].upper():r for r in ch}
    for k in dd.CHANNELS:
        r=names[k.upper()]
        if r["type"]!="EEG" or r["units"].lower() not in ("v","uv","µv","μv","microv"):raise ValueError("invalid physical channel")
        if require_status and (r.get("status")!="good" or float(r["sampling_frequency"])!=fs):raise ValueError("bad channel status/clock")

def pack(w,label,trial,p,run,source,delay=None,button=None):
    n=len(label);return dict(windows=w,condition=np.asarray(label),trial=np.asarray(trial,int),person=np.full(n,p),run=np.full(n,run),
        source=np.full(n,source),delay=np.full(n,-1.) if delay is None else np.asarray(delay,float),button=np.full(n,-1) if button is None else np.asarray(button,int))

def go_extract(p,r,m,root):
    import mne
    stem=f"sub-AB{p}/eeg/sub-AB{p}_task-gonogo_run-{r}"
    f,c=fetch(m,stem,("_eeg.set","_eeg.json","_events.tsv","_events.json","_channels.tsv"),VERSIONS["gonogo"],root)
    meta=json.loads(f["_eeg.json"].read_text());physical(read_tsv(f["_channels.tsv"]),500,False)
    if meta["SamplingFrequency"]!=500:raise ValueError("go sampling frequency")
    raw=mne.io.read_raw_eeglab(f["_eeg.set"],preload=True,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=500:raise ValueError("go source clock")
        trials=go_trials(read_tsv(f["_events.tsv"]),raw.n_times)
        w=dd.sample_power(raw,np.array([x[2:5] for x in trials]).ravel()).reshape(-1,3,7,5)
    finally:raw.close()
    x=pack(w,[x[1] for x in trials],[x[0] for x in trials],p,r,"gonogo",
        [x[6]/500 if x[6]>=0 else -1 for x in trials],[x[5] for x in trials])
    return x,dict(source=VERSIONS["gonogo"],checksums=c,license="CC0",annotated=60,eligible=len(trials),
        windows=["precue","cue+0.25s anticipation","target or fixed cue+2s for cue-only"],limitation="go/no-go tones differ; button-confirmed executed response, not command intention; some motion/artifact may remain")

def wair_trials(rows,n,fs=1024):
    a=clock(rows,fs,n);k=np.array([r["trial_type"] for r in rows]);dur=np.array([float(r["duration"]) for r in rows])
    if not (90<=len(a)<=120) or set(k)!={"right_hand","left_hand","rest"} or np.any(dur!=3) or np.any(np.diff(a)<6*fs) or np.any(a-3*fs<0) or np.any(a+3*fs>n+1):raise ValueError("self-paced epoch timing")
    # Original source is already segmented by movement onset; BIDS event code
    # may be reversed relative to prose, so require label consistency instead.
    v=np.array([r["value"] for r in rows])
    if any(len(set(v[k==z]))!=1 for z in set(k)) or len(set(v))!=3:raise ValueError("wair label conflict")
    return a,k

def wair_extract(p,r,m,root):
    import mne
    stem=f"sub-{p}/ses-0/eeg/sub-{p}_ses-0_task-imagery_run-0"
    f,c=fetch(m,stem,("_eeg.bdf","_eeg.json","_events.tsv","_events.json","_channels.tsv"),VERSIONS["wairagkar"],root)
    meta=json.loads(f["_eeg.json"].read_text());physical(read_tsv(f["_channels.tsv"]),1024)
    if meta["SamplingFrequency"]!=1024 or "movement onset" not in str(meta["SoftwareFilters"]):raise ValueError("epoch provenance")
    raw=mne.io.read_raw_bdf(f["_eeg.bdf"],preload=True,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=1024:raise ValueError("wair source clock")
        a,k=wair_trials(read_tsv(f["_events.tsv"]),raw.n_times)
        w=dd.sample_power(raw,(a[:,None]+1024*np.array([-3,-1,0])).ravel()).reshape(-1,3,7,5)
    finally:raw.close()
    return pack(w,np.where(k=="rest","rest","execution"),np.arange(len(a)),p,r,"wairagkar"),dict(source=VERSIONS["wairagkar"],checksums=c,
        license="CC-BY-4.0",annotated=len(a),eligible=len(a),windows=["early pre-onset","immediate pre-onset","post-onset"],limitation="segmented preprocessed data; rest aligned to epoch midpoint; no independently annotated cue; retrospective time windows not online predictions")

def acquire(source,root=ROOT,workers=3):
    with urlopen("https://data.nemar.org/"+VERSIONS[source]+"/manifest.json",timeout=60) as z:m={x["path"]:x for x in json.load(z)}
    root=Path(root)/source;root.mkdir(parents=True,exist_ok=True)
    def one(item):
        p,r=item;f=root/f"{source}-{p}-{r}.npz"
        if f.exists() and f.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory() as a:
                x,meta={"gonogo":go_extract,"wairagkar":wair_extract,"moving":moving_extract}[source](p,r,m,Path(a))
            np.savez_compressed(f,**x);f.with_suffix(".json").write_text(json.dumps(dict(meta,person=p,run=r,schema="v82-stage-v1",strict_gate_eligible=False),indent=2)+"\n")
            print(f.name,len(x["condition"]),{k:int((x["condition"]==k).sum()) for k in set(x["condition"])},flush=True)
        except Exception as e:print("ERROR",item,repr(e),flush=True)
    with ThreadPoolExecutor(workers) as pool:list(pool.map(one,tasks(source)))

def load(source,root=ROOT):
    out=[];meta=[]
    for p,r in tasks(source):
        f=Path(root)/source/f"{source}-{p}-{r}.npz";m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x={k:z[k] for k in z.files}
        n=len(x["condition"])
        if (m["source"],m["schema"],m["person"],m["run"],m["strict_gate_eligible"],m["eligible"])!=(VERSIONS[source],"v82-stage-v1",p,r,False,n) or x["windows"].shape!=(n,3,7,5) or not np.all(x["person"]==p) or not np.all(x["run"]==r) or not np.all(x["source"]==source) or len(set(x["trial"]))!=n:raise ValueError("checkpoint identity")
        allowed={"gonogo":{"go","nogo","cue_only"},"wairagkar":{"rest","execution"},"moving":{"rest","imagery","execution"}}[source]
        if set(x["condition"])!=allowed:raise ValueError("condition labels")
        out.append(x);meta.append(m)
    return td.concat(out),meta

def moving_markers(onset,desc,rows,n,fs=500):
    a=np.rint(np.asarray(onset)*fs).astype(int)
    if np.any(np.abs(np.asarray(onset)*fs-a)>1.1) or len(a)!=136 or np.any(np.diff(a)<=0) or list(desc)!=[f"Trigger#{i}" for i in range(1,18)]*8:raise ValueError("original marker order")
    z=a.reshape(8,17);expected=[];result=[]
    # Crosscheck the BIDS annotated rest/imagery phases against original
    # marker order. The execution phase is the next 6s instructed block,
    # not a verified kinematic onset. Three triplets per repeated sequence.
    for j,block in enumerate(z):
        for g,label in enumerate(("open_close","wrist_rotation","finger_tapping")):
            i=6*g
            for d,condition in ((0,"rest"),(2,"imagery"),(4,"execution")):
                t=block[i+d];end=block[i+d+1] if i+d+1<17 else (z[j+1,0] if j<7 else n)
                if t+5*fs<=end and t+5*fs<=n:result.append((3*(3*j+g)+d//2,condition,t))
                if d<4:expected.append((t,"rest" if d==0 else label))
    b=clock(rows,fs,n)
    if len(b)!=48 or any(abs(t-int(u))>1 or k!=row["trial_type"] or float(row["duration"])!=6 for (t,k),u,row in zip(expected,b,rows)):raise ValueError("BIDS/raw event mismatch")
    if any(sum(i[1]==c for i in result)<18 for c in ("rest","imagery","execution")):raise ValueError("insufficient complete instructed segments")
    return result

def moving_extract(p,r,m,root):
    import mne
    stem=f"sub-{p}/ses-0/eeg/sub-{p}_ses-0_task-imagery_run-0"
    f,c=fetch(m,stem,("_eeg.json","_events.tsv","_events.json","_channels.tsv"),VERSIONS["moving"],root)
    meta=json.loads(f["_eeg.json"].read_text());physical(read_tsv(f["_channels.tsv"]),500)
    if meta["SamplingFrequency"]!=500:raise ValueError("moving clock")
    path=[v for k,v in m.items() if k.startswith("sourcedata/edf/") and k.endswith(f"_Subj_{p:02d}_bci_32_gesture.edf")]
    if len(path)!=1:raise ValueError("raw record identity")
    row=path[0];url="https://data.nemar.org/"+VERSIONS["moving"]+"/"+row["path"]
    if row["bytes_url"]!=url:raise ValueError("unpinned marker source")
    rawfile=transfer(row,VERSIONS["moving"],root,"original.edf");c[row["path"]]=row["checksum"]
    raw=mne.io.read_raw_edf(rawfile,preload=True,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=500:raise ValueError("moving original clock")
        z=moving_markers(raw.annotations.onset,raw.annotations.description,read_tsv(f["_events.tsv"]),raw.n_times)
        w=dd.sample_power(raw,(np.array([i[2] for i in z])[:,None]+500*np.array([0,2,4])).ravel()).reshape(-1,3,7,5)
    finally:raw.close()
    return pack(w,[x[1] for x in z],[x[0] for x in z],p,r,"moving"),dict(source=VERSIONS["moving"],checksums=c,license="CC-BY-4.0",annotated=72,eligible=len(z),
        windows=["task onset+0s","task onset+2s","task onset+4s"],limitation="raw marker/BIDS agreement + published fixed rest-imagery-execution order; execution instructed, not kinematically verified; fixed order confound")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",choices=tuple(VERSIONS));p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--workers",type=int,default=3);a=p.parse_args();acquire(a.source,a.root,a.workers)
