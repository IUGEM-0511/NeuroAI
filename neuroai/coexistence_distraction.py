"""Optional Brandl positive-only held device challenge, never a risk test.
No cognitive-only class; no inference about accuracy or specificity.
"""
import argparse,csv,json,shutil,tempfile
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import independent_intent_data as dd,physio_trajectory_data as td
from .spatial_ocular_benchmark import sha_file

VERSION="nm000329/v1.0.1"
PEOPLE=(1,2)
CONDITIONS={"clean":1,"news":3,"numbers":4}
SCHEMA="coexistence-v76-brandl-positive-only-v1"
CACHE=Path("data/coexist_v76/brandl/features")
MANIFEST=Path("data/coexist_v76/brandl/manifest.json")

def extract(p,k,manifest,root,conditions=None,expected_trials=72):
    import mne
    conditions=CONDITIONS if conditions is None else conditions
    stem=f"sub-{p}/ses-0/eeg/sub-{p}_ses-0_task-imagery_run-{conditions[k]}_recording-{k}"
    checks={};paths={}
    for suffix in ("_eeg.bdf","_events.tsv","_channels.tsv","_eeg.json"):
        rel=stem+suffix;entry=manifest[rel];url="https://data.nemar.org/"+VERSION+"/"+rel
        if entry["bytes_url"]!=url:raise ValueError("unpinned file")
        f=root/Path(rel).name
        with urlopen(url,timeout=240) as z,f.open("wb") as w:shutil.copyfileobj(z,w)
        checks[rel]=sha_file(f,entry);paths[suffix]=f
    info=json.loads(paths["_eeg.json"].read_text())
    if info["SamplingFrequency"]!=1000:raise ValueError("clock")
    with paths["_channels.tsv"].open(encoding="utf-8-sig") as f:channel={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(c not in channel or channel[c]["type"]!="EEG" or channel[c]["units"]!="V" or channel[c]["status"]!="good" for c in dd.CHANNELS):raise ValueError("unverified physical channels/units")
    with mne.io.read_raw_bdf(paths["_eeg.bdf"],preload=False,verbose="ERROR") as raw:
        fs=int(raw.info["sfreq"])
        if fs!=1000:raise ValueError("sampling")
        ev=dd.events(paths["_events.tsv"],fs,raw.n_times)
        if len(ev)!=expected_trials or any(abs(d-4.5)>.01 or (v,t) not in (("1","left_hand"),("2","right_hand")) for _,d,v,t in ev):raise ValueError("unexpected trial annotations")
        on=np.array([a for a,_,_,_ in ev]);target=np.array([int(v) for _,_,v,_ in ev]);start=on+fs
        if (start+fs>raw.n_times).any() or (on[1:]<on[:-1]+4500).any():raise ValueError("trial bounds")
        # Read only the needed 1s chunks; dd.sample_power uses the existing
        # source-independent resample/physical EEG screen. No reference
        # means no relative model, and no invented nonmotor samples.
        chan=list(dd.CHANNELS)
        chunks=np.concatenate([raw.get_data(picks=chan,start=int(a),stop=int(a+fs)) for a in start],axis=1)
        with mne.io.RawArray(chunks,mne.create_info(chan,fs,"eeg"),verbose="ERROR") as epochs:
            power=dd.sample_power(epochs,np.arange(len(ev))*fs)
    n=len(ev);ref=np.full_like(power,np.nan)
    r=dd.make_rows(power,ref,ref.copy(),np.ones(n,int),np.full(n,k),np.arange(n),np.zeros(n,int),p,0,
        np.full(n,f"brandl-{p}-{k}"),np.arange(n)/n,"brandl",np.full(n,conditions[k]))
    r["target"]=target
    return r,dict(schema=SCHEMA,source=VERSION,person=p,condition=k,checksums=checks,annotated_trials=n,window="1-2s after annotated onset",positive_only=True)

def acquire(cache=CACHE,manifest_path=MANIFEST,workers=2,tmpdir=None):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);manifest_path=Path(manifest_path)
    if not manifest_path.exists():
        manifest_path.parent.mkdir(parents=True,exist_ok=True)
        with urlopen("https://data.nemar.org/"+VERSION+"/manifest.json",timeout=60) as z:manifest_path.write_bytes(z.read())
    rows={r["path"]:r for r in json.loads(manifest_path.read_text())}
    def one(item):
        p,k=item;f=cache/f"brandl-{p}-{k}.npz"
        if f.exists() and f.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory(dir=tmpdir) as d:r,m=extract(p,k,rows,Path(d))
            np.savez_compressed(f,**r);f.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
            print(p,k,len(r["y"]),flush=True)
        except Exception as e:
            print("ERROR",p,k,repr(e),flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(one,[(p,k) for p in PEOPLE for k in CONDITIONS]))

def audit(cache,base,motor,gate):
    result={};records=[]
    for p in PEOPLE:
        for k in CONDITIONS:
            f=Path(cache)/f"brandl-{p}-{k}.npz"
            if not f.exists():continue
            m=json.loads(f.with_suffix(".json").read_text())
            if (m["schema"],m["source"],m["person"],m["condition"],m["positive_only"])!=(SCHEMA,VERSION,p,k,True):raise ValueError("source provenance")
            with np.load(f,allow_pickle=False) as z:r={key:z[key] for key in z.files}
            if not (r["y"]==1).all() or not (r["person"]==p).all() or not (r["task"]==k).all():raise ValueError("not positive-only source")
            state,_,_=gate.route(r);a=base.score(r);b=motor.score(r);q=np.isfinite(a)&np.isfinite(b)
            result[f"{p}:{k}"]=dict(total=len(q),paired=int(q.sum()),score_mean_original=float(a[q].mean()) if q.any() else None,
                score_mean_coexist=float(b[q].mean()) if q.any() else None,unknown=int((state==-1).sum()),motor_route=int(np.isin(state,[1,2]).sum()))
            records.append(m)
    return dict(positive_only=True,records=records,results=result,qualified=False,reason="No cognitive-only comparator; confidence and gate coverage only, not AUC, recall or safety.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--manifest",type=Path,default=MANIFEST);p.add_argument("--tmpdir");p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    acquire(a.cache,a.manifest,a.workers,a.tmpdir)
