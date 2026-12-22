"""Reproduce OpenBMI v2.9 offline cross-date experiment (pinned NEMAR BIDS)."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
from urllib.request import urlopen
import numpy as np
from . import cross_day as cd

URL="https://data.nemar.org/nm000338/v1.0.5/"
ROOT=Path("data/openbmi")
REPORT=Path("reports/v2.9.0")
SUFFIXES=("_events.tsv","_events.json","_channels.tsv","_eeg.json","_eeg.bdf")
JOBS=tuple((p,d) for p in (*cd.TRAIN,*cd.DEV,*cd.AUDIT,*cd.TEST) for d in ((1,) if p in cd.TRAIN else (1,2)))

def prefix(p,d):
    return f"sub-{p}/ses-{d}/eeg/sub-{p}_ses-{d}_task-imagery_acq-train_run-1"

def dest(root,p,d,suffix):
    return root/f"sub-{p}"/f"ses-{d}"/(prefix(p,d).split("/")[-1]+suffix)

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def obtain(root,p,d,preloaded=False):
    out=[]
    for s in SUFFIXES:
        path=dest(root,p,d,s);path.parent.mkdir(parents=True,exist_ok=True)
        url=URL+prefix(p,d)+s
        if not path.exists():
            if preloaded:raise FileNotFoundError(path)
            for attempt in range(3):
                try:
                    tmp=path.with_suffix(path.suffix+".part")
                    with urlopen(url,timeout=120) as response,tmp.open("wb") as f:
                        expected=response.headers.get("Content-Length")
                        shutil.copyfileobj(response,f,1024*1024)
                    if expected is not None and tmp.stat().st_size!=int(expected):raise IOError("Incomplete content")
                    if s.endswith(".bdf") and tmp.stat().st_size<100_000_000:raise IOError("Invalid BDF size")
                    tmp.replace(path);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2)
        out.append(dict(subject=p,day=d,url=url,path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    return out

def events(path):
    with path.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f,delimiter="\t"))
    # BIDS value IDs differ from original MAT IDs! Use named trial_type only.
    if len(rows)!=100:raise ValueError(f"Expected 100 imagery cues in {path}")
    result=[]
    for row in rows:
        name=row["trial_type"]
        if name not in ("left_hand","right_hand") or float(row["duration"])!=4.:raise ValueError("Invalid event")
        sample=int(row["sample"])
        if abs(float(row["onset"])*1000-sample)>.51:raise ValueError("Onset/sample mismatch")
        result.append((sample,1 if name=="left_hand" else 2))
    if sum(c==1 for _,c in result)!=50 or any(b-a<7000 for (a,_),(b,_) in zip(result,result[1:])):raise ValueError("Unexpected cues")
    return result

def load_day(root,p,d):
    import mne
    path=dest(root,p,d,"_eeg.bdf")
    meta=json.loads(dest(root,p,d,"_eeg.json").read_text())
    if meta["SamplingFrequency"]!=1000. or "black fixation cross" not in meta["Instructions"]:raise ValueError("Unverified protocol")
    with dest(root,p,d,"_channels.tsv").open(encoding="utf-8-sig") as f:
        channels={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(ch not in channels or channels[ch]["type"]!="EEG" or channels[ch]["status"]!="good" for ch in cd.CHANNELS):raise ValueError("Required EEG channels absent or bad")
    raw=mne.io.read_raw_bdf(path,include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    if raw.info["sfreq"]!=1000 or abs(raw.n_times/1000-meta["RecordingDuration"])>2:raise ValueError("BDF sample count mismatch")
    x=raw.get_data(picks=list(cd.CHANNELS))*1e6
    raw.close()
    # Exactly 60 seconds; forty non-overlapping completed windows.
    pc,pg=cd.windows(x,list(range(0,60000,1500)))
    ref_ok=int(pg.sum())>=30
    ref=cd.reference(pc[pg]) if ref_ok else np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N)).copy()
    segments=[]; prev=0
    for t,(sample,label) in enumerate(events(dest(root,p,d,"_events.tsv"))):
        imagery,fix=cd.segment_starts(sample,prev,x.shape[-1]);prev=sample+4000
        if imagery is not None:segments.append((t,label,imagery))
        if fix is not None:segments.append((t,0,fix))
    starts=[i for _,_,pair in segments for i in pair]
    c,good=cd.windows(x,starts)
    c=c.reshape(-1,2,*c.shape[1:]);good=good.reshape(-1,2).all(1)
    y=np.array([v for _,v,_ in segments]);trial=np.array([t for t,_,_ in segments])
    return dict(p=p,day=d,c=c,ok=good,y=y,trial=trial,ref=ref,prefix_good=int(pg.sum()),ref_ok=ref_ok,n_samples=x.shape[-1])

def feats(day,ref):
    c=day["c"][day["ok"]]
    return cd.features(c.reshape(-1,*c.shape[2:]),ref).reshape(len(c),2,-1).mean(1)

def block(day,ref,first):
    take=(day["trial"][day["ok"]]<60)==first
    return feats(day,ref)[take],day["y"][day["ok"]][take]

def fit_block(pairs,mass):
    return [(x,y,w,None) for (x,y),w in zip(pairs,mass)]

def fit_heads(blocks):
    return [cd.fit_balanced(blocks,k) for k in (0,1,2)]

def mine(heads,pairs,masses):
    return [(x,y,m,cd.scores(heads,x)[:,2]) for (x,y),m in zip(pairs,masses)]

def predict_day(day,day1,heads,hard,uniform):
    n=len(day["y"]);ok=day["ok"];x1=feats(day,day1["ref"]);x2=feats(day,day["ref"] if day["ref_ok"] and day1["ref_ok"] else day1["ref"])
    b=np.full(n,-1);a=np.zeros((n,3));a[:,0]=1.;h=np.zeros(n);u=np.zeros(n)
    b[ok]=cd.predict(cd.scores(heads,x1))
    a[ok]=cd.scores(heads,x2)
    h[ok]=hard.predict_proba(x2)[:,1];u[ok]=uniform.predict_proba(x2)[:,1]
    if not (day["ref_ok"] and day1["ref_ok"]):
        # No trustworthy paired reference: all candidates exactly preserve baseline.
        a[:]=0.;a[:,0]=1.;a[b==1]=[0.,1.,0.];a[b==2]=[0.,0.,1.]
        h[:]=0.;u[:]=0.;h[b==2]=1.;u[b==2]=1.
    return dict(person=day["p"],y=day["y"],base=b,aligned=a,hard=h,uniform=u,ok=ok)

def summarize(records,params=None,approved=False):
    methods=("day1_frozen","day2_aligned","aligned_hard_fixed","aligned_uniform_fixed","frozen_candidate","selected_policy")
    totals={m:[] for m in methods}; by_person=[]
    for r in records:
        b=r["base"];a=r["aligned"];h=r["hard"];u=r["uniform"]
        a_only=cd.predict(a)
        fixed=(.70,.65,.35)
        pred={"day1_frozen":b,"day2_aligned":a_only,
              "aligned_hard_fixed":cd.candidate(b,a,h,fixed),
              "aligned_uniform_fixed":cd.candidate(b,a,u,fixed),
              "frozen_candidate":b if params is None else cd.candidate(b,a,h,params)}
        pred["selected_policy"]=pred["frozen_candidate"] if approved else b
        for m in methods:totals[m].append(pred[m])
        by_person.append({"person":r["person"],"quality_rejects":int((~r["ok"]).sum()),"methods":{m:cd.counts(r["y"],pred[m]) for m in methods}})
    y=np.concatenate([r["y"] for r in records])
    return {"methods":{m:cd.counts(y,np.concatenate(totals[m])) for m in methods},"by_person":by_person,"paired_frozen_candidate":None if params is None else cd.compare(records,params),"paired_hard_fixed":cd.compare(records,(.70,.65,.35)),"paired_uniform_fixed":cd.compare([{**r,"hard":r["uniform"]} for r in records],(.70,.65,.35))}

def run(root,report,workers,preloaded):
    report.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    with ThreadPoolExecutor(workers) as ex:
        manifest=[r for batch in ex.map(lambda j:obtain(root,*j,preloaded),JOBS) for r in batch]
    pinned=Path("benchmarks/v2.9.0/openbmi_manifest.json")
    if pinned.exists():
        expected=json.loads(pinned.read_text())
        if [(v["url"],v["bytes"],v["sha256"]) for v in manifest]!=[(v["url"],v["bytes"],v["sha256"]) for v in expected]:raise ValueError("Source manifest mismatch")
    (report/"openbmi_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    # Keep held-day data unread until the policy is frozen.
    days={}
    def read(p,d):
        if (p,d) not in days:
            days[p,d]=load_day(root,p,d)
            z=days[p,d];print("read",p,d,"segments",len(z["y"]),"good",int(z["ok"].sum()),"prefix",z["prefix_good"],flush=True)
        return days[p,d]
    core=[read(p,1) for p in cd.TRAIN]
    source_first=[block(z,z["ref"],True) for z in core]
    source_mine=[block(z,z["ref"],False) for z in core]
    source_heads=fit_heads(fit_block(source_first,[1/len(core)]*len(core)))
    source_hard=mine(source_heads,source_mine,[.5/len(core)]*len(core))
    def person(p):
        d1=read(p,1)
        person_first=block(d1,d1["ref"],True)
        heads=fit_heads(fit_block([*source_first,person_first],[.5/len(core)]*len(core)+[.5]))
        person_mine=block(d1,d1["ref"],False)
        mining=[*source_hard,*mine(heads,[person_mine],[.5])]
        hard=cd.fit_balanced(mining,2,hard=True)
        uniform=cd.fit_balanced(mining,2,hard=False)
        # Day two labels are used only later for offline metrics (not features or model fitting).
        return predict_day(read(p,2),d1,heads,hard,uniform)
    dev=[person(p) for p in cd.DEV]
    frozen=cd.select(dev);print("frozen",frozen,flush=True)
    aud=[person(p) for p in cd.AUDIT]
    audited=cd.audit(aud,frozen);print("audit",audited,flush=True)
    test=[person(p) for p in cd.TEST]
    metrics={"version":"2.9.0","protocol":{"dataset":"NEMAR nm000338 v1.0.5 OpenBMI BIDS","run":"acq-train_run-1 only","source":list(cd.TRAIN),"dev":list(cd.DEV),"audit":list(cd.AUDIT),"test":list(cd.TEST),"channels":list(cd.CHANNELS),"baseline_threshold":cd.BASE,"prefix_seconds":cd.PREFIX,"audit_alpha_per_negative_class":cd.ALPHA,"risk_budget":cd.BUDGET,"grid_size":len(cd.GRID)},
             "data":{"files":len(manifest),"bdf":len(JOBS),"bytes":sum(v["bytes"] for v in manifest),"days":[{"person":p,"day":d,"samples":z["n_samples"],"n_segments":len(z["y"]),"valid_segments":int(z["ok"].sum()),"prefix_good":z["prefix_good"],"reference_available":z["ref_ok"]} for (p,d),z in sorted(days.items())]},
             "frozen":frozen,"audit":audited,"development":summarize(dev,frozen["params"],audited["statistical"]),"independent_audit":summarize(aud,frozen["params"],audited["statistical"]),"test":summarize(test,frozen["params"],audited["statistical"]),"seconds":round(time.monotonic()-start,2)}
    (report/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics["test"]["methods"],indent=2),flush=True)
    return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--preloaded",action="store_true")
    a=p.parse_args();run(a.root,a.report,a.workers,a.preloaded)

if __name__=="__main__":main()
