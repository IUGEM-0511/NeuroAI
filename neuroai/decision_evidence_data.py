"""v8.4: matched-cue pre-EMG diagnostics on sensorized grasping trials.

The physical EMG detector identifies an activity-onset proxy, independently of
EEG. Hardware contact verifies that movement occurred later. All these trials
are instructed executions, never spontaneous cancellations or authorization.
"""
import argparse,json,tempfile
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import periodogram
from .intent_stage_data import fetch,read_tsv,clock
from .spatial_ocular_benchmark import sha_file

VERSION="nm001341/v1.0.1"
ROOT=Path("data/decision_v84")
FIT=(4,6,14,3)
HELD=(5,7,2,8)
FS=1000
EPOCH=9000
CHANNELS=("C3","Cz","C4","FC3","FCz","FC4","CP3","CP4","F3","F4","P3","P4","VEOG","HEOG")
MUSCLES=("DA","BB","TB","ECR","ECU","EDC","FCR","FDS","FCU","APB","FDI","ADM","FPL")
SUFFIX=("_channels.tsv","_eeg.json","_eeg.vhdr","_eeg.vmrk","_events.tsv","_eeg.eeg")
WINDOW=600
GUARDS=(450,150)
MIN_GAP=250
BASE_END=-1000
BLOCK=20

def trials(rows,n):
    """Parse hardware events; incomplete mechanical triggers are excluded, not cancellations."""
    a=clock(rows,FS,n);on=[i for i,r in enumerate(rows) if r["trial_type"].startswith("led_on_")]
    if n%EPOCH or len(on)!=n//EPOCH or not np.array_equal(a[on],np.arange(len(on))*EPOCH+1999):raise ValueError("epoch/cue identity")
    result=[];incomplete=0
    for j,k in enumerate(on):
        end=on[j+1] if j+1<len(on) else len(rows)
        sub=rows[k:end];inds=a[k:end];r=sub[0];grip=r["grip_type"];block=int(r["block_index"])
        if grip not in ("PG","UG","WH") or r["trial_type"]!="led_on_"+grip or any(x["grip_type"]!=grip or int(x["block_index"])!=block for x in sub):raise ValueError("trial condition")
        if sub[-1]["trial_type"]!="led_off" or inds[-1]!=inds[0]+5000:raise ValueError("LED offset")
        if any(x["event_complete_trial"]!="1" for x in sub):
            incomplete+=1;continue
        if [x["trial_type"] for x in sub]!=["led_on_"+grip,"object_touch","object_lift","led_off"]:raise ValueError("complete hardware trigger identity")
        if not inds[0]<inds[1]<inds[2]<inds[3]:raise ValueError("hardware chronology")
        result.append(dict(trial=j,grip=grip,block=block,cue=int(inds[0]),touch=int(inds[1]),lift=int(inds[2])))
    return result,incomplete

def emg_activity(emg):
    """20ms within-block derivative RMS, no acausal EEG processing.

    Baseline is fixed inside the same 9s epoch, [-1600,-600] ms before cue.
    Normalize each muscle against baseline median and MAD, then require
    both robust z >= 5 and >= 1.8-fold baseline energy.
    """
    x=np.asarray(emg,float)
    if x.shape!=(13,EPOCH) or not np.isfinite(x).all():raise ValueError("physical EMG epoch")
    blocks=x.reshape(13,-1,BLOCK)
    energy=np.sqrt(np.mean(np.diff(blocks,axis=2)**2,axis=2))
    base=energy[:,20:70];med=np.median(base,axis=1,keepdims=True);mad=np.median(np.abs(base-med),axis=1,keepdims=True)
    scale=np.maximum(1.4826*mad,np.maximum(med*.1,1e-12))
    z=(energy-med)/scale;fold=energy/np.maximum(med,1e-12)
    high=(z>=5)&(fold>=1.8)
    return z,high

def onset_from_activity(z,high,touch_rel):
    """Earliest sustained activity; validate a second muscle within 120ms.

    EMG detects activity, not subjective intention. The detected block is at
    most 20ms resolution. Reject pre-cue persistent bursts and unsupported
    candidates rather than jumping forward to a later convenient onset.
    """
    if z.shape!=high.shape or z.shape!=(13,EPOCH//BLOCK):raise ValueError("EMG activity shape")
    sustained=high[:,:-1]&high[:,1:]
    # Relative cue sample = 1999, block boundary at sample 2000.
    if sustained[:,70:100].any():return None,"pre_cue_active"
    last=min((touch_rel-50)//BLOCK+100,len(sustained[0])-6)
    any_start=np.flatnonzero(sustained[:,100:last].any(axis=0))
    if not len(any_start):return None,"no_pretouch_burst"
    j=int(any_start[0])+100
    if sustained[:,j:j+6].any(axis=1).sum()<2:return None,"single_muscle_unconfirmed"
    if high[:,j-7:j].any():return None,"unclean_onset_guard"
    return j*BLOCK-1999,"eligible"

def pair_trials(items,min_gap=MIN_GAP):
    """Greedy nearest order within identical grip/block, no trial reuse.

    Prefer the currently underrepresented fast-before/after order sign
    before the index distance; metadata never enters the candidate model.
    """
    out=[];used=set();balance=0
    cand=[]
    for i,a in enumerate(items):
        for b in items[i+1:]:
            if a["block"]!=b["block"] or a["grip"]!=b["grip"]:continue
            fast,slow=sorted((a,b),key=lambda x:x["latency"])
            gap=slow["latency"]-fast["latency"]
            if gap<min_gap:continue
            cand.append((fast,slow,gap))
    while True:
        valid=[(a,b,g) for a,b,g in cand if a["trial"] not in used and b["trial"] not in used]
        if not valid:break
        fast,slow,gap=min(valid,key=lambda x:(abs(balance+(1 if x[0]["trial"]<x[1]["trial"] else -1)),abs(x[0]["trial"]-x[1]["trial"]),x[2],x[0]["trial"],x[1]["trial"]))
        out.append((fast,slow));used.update((fast["trial"],slow["trial"]));balance+=1 if fast["trial"]<slow["trial"] else -1
    return out

def window(raw,epoch,cue,rel_end,names,anchor=None,guard=150):
    """Past-only read confined to one epoch and guarded against physical EMG."""
    end=cue+int(rel_end);start=end-WINDOW
    if start<epoch or end>epoch+EPOCH or (anchor is not None and end>anchor-guard):raise ValueError("window/EMG boundary")
    x=np.asarray(raw[start:end,names],float).T
    if x.shape!=(len(names),WINDOW) or not np.isfinite(x).all():raise ValueError("window shape")
    f,p=periodogram(x,fs=FS,axis=1,window="hann",detrend="constant",scaling="spectrum")
    bands=np.stack([np.log(np.maximum(p[:,(f>=a)&(f<b)].sum(1),1e-12)) for a,b in ((8,13),(13,20),(20,30),(35,85))],axis=1)
    # Readiness-potential proxy: short-window means, no future-sample filtering.
    means=x.reshape(len(names),3,-1).mean(2)
    amp=np.log1p(np.ptp(x,axis=1))
    return np.c_[bands,means,amp]

def feature_pair(raw,fast,slow,names):
    """Equal cue-relative windows; both trials have independently quiet EMG."""
    rows=[]
    for y,t in ((1,fast),(0,slow)):
        end=fast["latency"]
        ref=window(raw,t["trial"]*EPOCH,t["cue"],BASE_END,names)
        x=[];mus=[]
        for guard in GUARDS:
            rel_end=end-guard;beg=(1999+rel_end-WINDOW)//BLOCK;stop=(1999+rel_end+BLOCK-1)//BLOCK
            if beg<0 or stop>len(t["high"][0]) or t["high"][:,beg:stop].any():return None
            x.append(window(raw,t["trial"]*EPOCH,t["cue"],rel_end,names,t["cue"]+t["latency"],guard))
            mus.append(np.max(t["z"][:,beg:stop],axis=1))
        rows.append(dict(y=y,t=t,reference=ref,windows=np.stack(x),emg=np.stack(mus)))
    return rows

def parse_record(p,files,checksums):
    ch=read_tsv(files["_channels.tsv"]);names=[r["name"] for r in ch];meta=json.loads(files["_eeg.json"].read_text())
    header=files["_eeg.vhdr"].read_text(encoding="utf-8-sig")
    if (meta["EEGChannelCount"],meta["EOGChannelCount"],meta["EMGChannelCount"],meta["SamplingFrequency"],meta["EpochLength"])!=(62,2,13,FS,9.0):raise ValueError("channel/epoch metadata")
    if len(ch)!=77 or len(set(names))!=77 or any(float(r["sampling_frequency"])!=FS or r["units"]!="µV" or r["status"]!="good" for r in ch):raise ValueError("channel metadata")
    if any(token not in header for token in ("DataOrientation=MULTIPLEXED","BinaryFormat=IEEE_FLOAT_32","SamplingInterval=1000","NumberOfChannels=77")):raise ValueError("header")
    if any(f"Ch{i}={r['name']},,1,µV" not in header for i,r in enumerate(ch,1)):raise ValueError("header channel order")
    by={r["name"]:r["type"] for r in ch}
    if any(by[k]!="EEG" for k in CHANNELS[:-2]) or any(by[k]!="EOG" for k in CHANNELS[-2:]) or any(by[k]!="EMG" for k in MUSCLES):raise ValueError("physical modalities")
    if files["_eeg.eeg"].stat().st_size% (77*4):raise ValueError("binary size")
    raw=np.memmap(files["_eeg.eeg"],dtype="<f4",mode="r").reshape(-1,77)
    tr,incomplete=trials(read_tsv(files["_events.tsv"]),len(raw))
    ni=[names.index(k) for k in CHANNELS];mi=[names.index(k) for k in MUSCLES]
    valid=[];excluded={"incomplete_hardware":incomplete}
    for t in tr:
        e=t["trial"]*EPOCH
        z,high=emg_activity(raw[e:e+EPOCH,mi].T)
        latency,reason=onset_from_activity(z,high,t["touch"]-t["cue"])
        if latency is None or not (latency>=MIN_GAP and latency<t["touch"]-t["cue"]-40):
            k=reason if latency is None else "latency_outside_guard";excluded[k]=excluded.get(k,0)+1;continue
        valid.append(dict(t,latency=latency,z=z,high=high))
    def collect(min_gap):
        pair=pair_trials(valid,min_gap);rows=[];rejected=0
        for i,(fast,slow) in enumerate(pair):
            r=feature_pair(raw,fast,slow,ni)
            if r is None:rejected+=1;continue
            for x in r:rows.append(dict(x,pair=i,anchor=fast["latency"]))
        result=dict(windows=np.array([x["windows"] for x in rows]).reshape(-1,2,14,8),
            reference=np.array([x["reference"] for x in rows]).reshape(-1,14,8),
            emg=np.array([x["emg"] for x in rows]).reshape(-1,2,13),person=np.full(len(rows),p),y=np.array([x["y"] for x in rows],int),
            pair=np.array([x["pair"] for x in rows],int),trial=np.array([x["t"]["trial"] for x in rows],int),
            grip=np.array([x["t"]["grip"] for x in rows],dtype="U2"),block=np.array([x["t"]["block"] for x in rows],int),
            latency=np.array([x["t"]["latency"] for x in rows],int),anchor=np.array([x["anchor"] for x in rows],int),
            touch=np.array([x["t"]["touch"]-x["t"]["cue"] for x in rows],int))
        return result,len(pair),rejected
    result,pairs,rejected=collect(MIN_GAP)
    secondary,npairs,nrejected=collect(100)
    result.update({"sens_"+k:v for k,v in secondary.items()})
    progression=[]
    for t in valid:
        r=feature_pair(raw,t,t,ni)
        if r is not None:progression.append(r[0])
    result.update(progress=np.array([x["windows"] for x in progression]).reshape(-1,2,14,8),
                  progress_reference=np.array([x["reference"] for x in progression]).reshape(-1,14,8),
                  progress_emg=np.array([x["emg"] for x in progression]).reshape(-1,2,13),
                  progress_latency=np.array([x["t"]["latency"] for x in progression],int),
                  progress_person=np.full(len(progression),p,int))
    rec=dict(person=p,source=VERSION,license="CC0",checksums=checksums,annotated=int(len(raw)//EPOCH),
        eligible_onsets=len(valid),excluded=excluded,matched_pairs=pairs,rejected_paired_emg=rejected,retained_pairs=len(result["y"])//2,
        sensitivity_matched_pairs=npairs,sensitivity_rejected_pairs=nrejected,sensitivity_retained_pairs=len(secondary["y"])//2,progression_trials=len(progression),
        emg_onsets=[dict(trial=t["trial"],latency=t["latency"],touch=t["touch"]-t["cue"],grip=t["grip"],block=t["block"]) for t in valid],
        strict_gate_eligible=False,source_limit="instructed executions, measured EMG onset proxy, no voluntary cancellation")
    return result,rec

def acquire(root=ROOT,workers=3,raw_root=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with urlopen("https://data.nemar.org/"+VERSION+"/manifest.json",timeout=60) as f:m={x["path"]:x for x in json.load(f)}
    def one(p):
        out=root/f"preh-{p}.npz"
        if out.exists() and out.with_suffix(".json").exists():return
        stem=f"sub-{p:02d}/eeg/sub-{p:02d}_task-prehension"
        if raw_root is None:
            with tempfile.TemporaryDirectory() as tmp:
                f,c=fetch(m,stem,SUFFIX,VERSION,Path(tmp));z,rec=parse_record(p,f,c)
        else:
            f={s:Path(raw_root)/f"{p:02d}"/Path(stem+s).name for s in SUFFIX}
            c={stem+s:sha_file(f[s],m[stem+s]) for s in SUFFIX};z,rec=parse_record(p,f,c)
        np.savez_compressed(out,**z);out.with_suffix(".json").write_text(json.dumps(rec,indent=2)+"\n")
        print(p,rec["annotated"],rec["eligible_onsets"],rec["retained_pairs"],rec["excluded"],flush=True)
    with ThreadPoolExecutor(workers) as pool:list(pool.map(one,(*FIT,*HELD)))

def load(root=ROOT):
    out=[];meta=[]
    for p in (*FIT,*HELD):
        f=Path(root)/f"preh-{p}.npz";m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x={k:z[k] for k in z.files}
        n=len(x["y"])
        if (m["person"],m["source"],m["retained_pairs"],m["strict_gate_eligible"])!=(p,VERSION,n//2,False) or x["windows"].shape!=(n,2,14,8) or x["reference"].shape!=(n,14,8) or x["emg"].shape!=(n,2,13) or not np.all(x["person"]==p) or n%2:raise ValueError("record identity")
        if any(not np.isfinite(x[k]).all() for k in ("windows","reference","emg")) or np.any(x["touch"]<=x["latency"]) or len(set(x["trial"]))!=n:raise ValueError("record evidence")
        for pair in np.unique(x["pair"]):
            q=np.flatnonzero(x["pair"]==pair)
            if len(q)!=2 or set(x["y"][q])!={0,1} or len(set(x["grip"][q]))!=1 or len(set(x["block"][q]))!=1 or len(set(x["anchor"][q]))!=1:raise ValueError("pair identity")
            j=q[x["y"][q]==1][0];k=q[x["y"][q]==0][0]
            if x["anchor"][j]!=x["latency"][j] or x["latency"][k]-x["latency"][j]<MIN_GAP:raise ValueError("pair timing")
        for prefix,gap in (("sens_",100),):
            y=x[prefix+"y"];n2=len(y)
            if n2//2!=m["sensitivity_retained_pairs"] or n2%2 or x[prefix+"windows"].shape!=(n2,2,14,8) or not np.all(x[prefix+"person"]==p):raise ValueError("sensitivity shape")
            for pair in np.unique(x[prefix+"pair"]):
                q=np.flatnonzero(x[prefix+"pair"]==pair)
                if len(q)!=2 or set(y[q])!={0,1} or len(set(x[prefix+"grip"][q]))!=1 or len(set(x[prefix+"block"][q]))!=1 or len(set(x[prefix+"anchor"][q]))!=1:raise ValueError("sensitivity pair")
                j=q[y[q]==1][0];k=q[y[q]==0][0]
                if x[prefix+"anchor"][j]!=x[prefix+"latency"][j] or x[prefix+"latency"][k]-x[prefix+"latency"][j]<gap:raise ValueError("sensitivity timing")
        if x["progress"].shape!=(m["progression_trials"],2,14,8) or not np.isfinite(x["progress"]).all() or not np.all(x["progress_person"]==p):raise ValueError("progression identity")
        out.append(x);meta.append(m)
    return {k:np.concatenate([x[k] for x in out]) for k in out[0]},meta

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--workers",type=int,default=3);p.add_argument("--raw-root",type=Path);a=p.parse_args()
    acquire(a.root,a.workers,a.raw_root)
