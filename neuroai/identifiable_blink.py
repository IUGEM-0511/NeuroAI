"""Independent ZuCo optical blink labels, not EOG or motor-imagery ground truth."""
import argparse,csv,gzip,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from . import identifiable_ocular as io, ocular_correction as oc, spatial_ocular_benchmark as b
from .delayed_intent_benchmark import lock
DS="nm000278";VER="v1.0.1";ROOT=Path("data/identifiable_v59")
HISTORY=("ZPH","ZKB");HELD=("ZDN","ZJS");RUNS=(6,7,8)
SENSORS=("E8","E25","E126","E127")
POLICY=dict(dataset=DS,version=VER,history=HISTORY,unseen=HELD,runs=RUNS,
    source="ZuCo 1.0 natural reading, 128 EEG / EyeLink optical annotations, 500 Hz; selected by file size, not outcomes",
    partition="historical subject run6 fit, run7 tune, run8 confirm; both unseen subjects runs6-8 untouched; no subject or test refit",
    features="frontal/infraorbital EEG proxy E8-E126 and E25-E127 and lateral difference; no optical predictor. Optical blink labels independent from EEG proxy, not proof of artifact amplitude or motor source",
    labels="disjoint 1s EEG windows aligned to BIDS onset clock; positive >=40 ms annotated blink overlap, negative no annotation within ±250 ms with >=90% valid pupil samples; require complete tracker coverage and at least 50% valid pupil on positive; others excluded",
    risk="historical tuning FPR <=10%, recall >=20%; independent historical confirmation FPR <=20%, recall >=20%; no post-hold threshold adjustment")
def fetch(m,p,prepare):
    rec=m[p];f=ROOT/DS/"raw"/p
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        from urllib.request import urlopen
        import shutil
        if rec["bytes_url"]!=f"https://data.nemar.org/{DS}/{VER}/{p}":raise ValueError("Unpinned source")
        f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(f.suffix+".part")
        with urlopen(rec["bytes_url"],timeout=180) as a,tmp.open("wb") as o:shutil.copyfileobj(a,o)
        b.sha_file(tmp,rec);tmp.replace(f)
    b.sha_file(f,rec);return f
def manifest(prepare):
    f=ROOT/DS/"manifest.json"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        from urllib.request import urlopen
        f.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(f"https://data.nemar.org/{DS}/{VER}/manifest.json",timeout=60) as a:f.write_bytes(a.read())
    return {a["path"]:a for a in json.loads(f.read_text())}
def labels(starts,fs,events,pupil,offset):
    y=np.full(len(starts),-1,int)
    if any(not np.isfinite(a+d) or d<=0 for a,d in events):raise ValueError("Invalid optical blink duration")
    for j,s in enumerate(starts):
        lo=s/fs;hi=lo+1;k=int(np.ceil((lo-offset)*fs-1e-9))
        if k<0 or k+fs>len(pupil):continue
        cov=np.mean(np.isfinite(pupil[k:k+fs])&(pupil[k:k+fs]>0))
        overlap=sum(max(0,min(hi,a+d)-max(lo,a)) for a,d in events)
        near=any(a<hi+.25 and a+d>lo-.25 for a,d in events)
        if overlap>=.04-1e-9 and cov>=.5:y[j]=1
        elif not near and cov>=.9:y[j]=0
    return y
def record(p,run,m,prepare=False):
    import mne
    stem=f"sub-{p}/eeg/sub-{p}_task-tsr_run-{run}"
    suff=("_eeg.eeg","_eeg.vhdr","_eeg.vmrk","_eeg.json","_channels.tsv","_events.tsv","_events.json","_recording-eyetrack_physio.tsv.gz","_recording-eyetrack_physio.json")
    f={k:fetch(m,stem+k,prepare) for k in suff}
    with f["_channels.tsv"].open(encoding="utf-8-sig") as a:
        ch={r["name"]:r for r in csv.DictReader(a,delimiter="\t")}
    if any(ch[k]["type"]!="EEG" or ch[k]["status"]!="good" for k in SENSORS):raise ValueError("Frontal proxy missing or flagged")
    meta=json.loads(f["_recording-eyetrack_physio.json"].read_text());fs=int(meta["SamplingFrequency"]);start=float(meta["StartTime"])
    if fs!=500 or not np.isfinite(start):raise ValueError("Optical sampling clock")
    with gzip.open(f["_recording-eyetrack_physio.tsv.gz"],"rt") as a:
        data=np.genfromtxt(a,delimiter="\t",missing_values=["n/a","NaN"],filling_values=np.nan)
    pupil=data[:,meta["Columns"].index("eye1_pupil_size")]
    with f["_events.tsv"].open(encoding="utf-8-sig") as a:
        events=[(float(r["onset"]),float(r["duration"])) for r in csv.DictReader(a,delimiter="\t") if r["trial_type"]=="blink"]
    if not events:raise ValueError("No optical blink annotations")
    if any(abs((a-start)*fs-round((a-start)*fs))>.500001 or abs(d*fs-round(d*fs))>1e-5 for a,d in events):raise ValueError("Annotation clock not on optical sample grid")
    raw=mne.io.read_raw_brainvision(f["_eeg.vhdr"],verbose="ERROR")
    try:
        if raw.info["sfreq"]!=fs:raise ValueError("EEG/optical rate mismatch")
        x=raw.get_data(picks=list(SENSORS))*1e6
    finally:raw.close()
    if not any(0<=a<len(x[0])/fs for a,d in events):raise ValueError("Annotation out of recording")
    e=np.stack([x[0]-x[2],x[1]-x[3],x[0]-x[1]])
    s=np.arange(fs,len(e[0])-fs+1,fs);y=labels(s,fs,events,pupil,start);feat=io.eye_features(oc.windows(e,s,fs),fs)
    q=(y>=0)&np.isfinite(feat).all(1)
    return feat[q],y[q],dict(source={stem+k:m[stem+k]["checksum"] for k in suff},annotated_blinks=len(events),all_windows=len(s),retained=int(q.sum()),positive=int((y[q]==1).sum()),negative=int((y[q]==0).sum()),optical_start=start)
def run(out,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"blink-protocol.json",POLICY);m=manifest(prepare)
    def load(people,runs):
        res=[(p,r,record(p,r,m,prepare)) for p in people for r in runs]
        return np.concatenate([v[0] for p,r,v in res]),np.concatenate([v[1] for p,r,v in res]),{f"{p}-{r}":v[2] for p,r,v in res}
    a,y,src=load(HISTORY,[6]);t,ty,ts=load(HISTORY,[7]);c,cy,cs=load(HISTORY,[8])
    model=io.EyeConfidence().fit(a,y).tune(t,ty);confirm=model.confirm(c,cy)
    lock(out/"blink-history.json",dict(source={**src,**ts,**cs},threshold=model.threshold,selection=model.selected,confirmation=confirm))
    x,y,hs=load(HELD,RUNS);p=model.score(x);q=np.isfinite(p)
    def result(p,y):
        return dict(auc=float(roc_auc_score(y,p)) if len(set(y))==2 and np.isfinite(p).all() else None,threshold_metrics=model.rates(p,y,model.threshold) if model.threshold is not None else None)
    res=result(p[q],y[q]);res["source"]=hs;res["historical_authorized"]=bool(confirm and confirm["pass"])
    # Individual results on the same frozen score; do not refit.
    i=0;res["per_person"]={}
    for person in HELD:
        n=sum(hs[f"{person}-{r}"]["retained"] for r in RUNS);res["per_person"][person]=result(p[i:i+n],y[i:i+n]);i+=n
    lock(out/"blink-held.json",res)
    print("BLINK",res["auc"],res["threshold_metrics"],"confirmation",confirm,flush=True)
    cache=ROOT/"features";cache.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache/"blink-held.npz",features=x,labels=y,confidence=p)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.9.0"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.prepare)
