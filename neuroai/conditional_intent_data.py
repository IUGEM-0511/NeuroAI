"""New Forenzo MI/OSA/co-occurrence cross-run diagnostic, NOT causal validation.

Pinned original MAT source, physically labeled EEG, one complete feedback
second per eligible trial. Pre-feedback reference is cue-period, not rest.
Each run has only one task: never relabel it as a mixed randomized trial run.
"""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen
import shutil
import numpy as np
from sklearn.metrics import roc_auc_score
from . import independent_intent_data as dd, independent_intent as ii, physio_trajectory_data as td
from .spatial_ocular_benchmark import sha_file

VERSION="nm000209/v1.0.4"
SCHEMA="conditional-v75-forenzo-lr-first-feedback-second-v1"
PEOPLE=(1,2,3)
SESSIONS=(1,2)
MODES=("MI","OSA","MIOSA")
ROOT=Path("data/conditional_v75/raw")
CACHE=Path("data/conditional_v75/features")

def source(person,session,mode,root,prepare=False,run=1,axis="LR"):
    if run not in (1,2,3) or axis not in ("LR","2D"):raise ValueError("invalid source run/axis")
    root=Path(root);manifest=root/"manifest.json"
    if not manifest.exists():
        if not prepare:raise FileNotFoundError(manifest)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen("https://data.nemar.org/"+VERSION+"/manifest.json",timeout=60) as z:manifest.write_bytes(z.read())
    stem=f"Subject{person:02d}_Session{session}_{axis}_{mode}_R{run:02d}.mat"
    rel=f"sourcedata/Subject{person:02d}/publicData/{stem}"
    rows={r["path"]:r for r in json.loads(manifest.read_text())};r=rows[rel]
    url="https://data.nemar.org/"+VERSION+"/"+rel
    if r["bytes_url"]!=url:raise ValueError("unpinned source")
    p=root/stem
    if not p.exists():
        if not prepare:raise FileNotFoundError(p)
        tmp=p.with_suffix(".part")
        with urlopen(url,timeout=180) as z,tmp.open("wb") as w:shutil.copyfileobj(z,w)
        sha_file(tmp,r);tmp.replace(p)
    return p,sha_file(p,r)

def valid_trials(latency,duration,target,samples,fs,classes=(1,2)):
    """MATLAB sample numbering: 1-based event onset. No incomplete windows."""
    l=np.asarray(latency,float);d=np.asarray(duration,float);t=np.asarray(target,int)
    if not (l.shape==d.shape==t.shape==(25,)) or not np.isfinite(l).all() or not np.isfinite(d).all() or not np.isin(t,classes).all():
        raise ValueError("trial annotation")
    if not np.array_equal(l,l.astype(int)) or not np.array_equal(d,d.astype(int)):raise ValueError("noninteger sample clock")
    start=l.astype(int)-1;end=start+d.astype(int)
    if (start<0).any() or (d<=0).any() or (end>samples).any() or (start[1:]<end[:-1]).any():raise ValueError("overlap or invalid event")
    prev=np.r_[0,end[:-1]]
    q=(d>=fs)&(start-2*fs>=prev)
    return start,q

def extract(person,session,mode,root=ROOT,prepare=False,run=1,axis="LR",temporal=False):
    import h5py,mne
    path,checksum=source(person,session,mode,root,prepare,run,axis)
    def chars(v):return "".join(chr(int(x)) for x in np.asarray(v).ravel())
    with h5py.File(path) as f:
        g=f["eeg"];fs=int(g["fs"][0,0])
        if fs!=1000 or chars(g["axis"])!=axis or chars(g["task"])!=mode or int(chars(g["subject"]))!=person or int(chars(g["session"]))!=session or chars(g["run"])!=f"R{run:02d}":raise ValueError("source metadata mismatch")
        names=[chars(f[x]) for x in g["labels"][()].ravel()]
        if len(names)!=64 or len(set(names))!=64 or not set(x.upper() for x in dd.CHANNELS)<=set(names):raise ValueError("physical EEG labels")
        data=g["data"];samples=data.shape[0]
        if data.shape!=(samples,68) or g["times"].shape!=(samples,1) or not np.allclose(g["times"][:,0],np.arange(samples),rtol=0,atol=1e-6):raise ValueError("native sample clock")
        ev=g["event"];kind=[chars(f[x]) for x in ev["type"][()].ravel()]
        if kind!=["TrialStart"]*25:raise ValueError("unexpected event label")
        lat=np.array([float(f[x][0,0]) for x in ev["latency"][()].ravel()])
        dur=np.array([float(f[x][0,0]) for x in ev["duration"][()].ravel()])
        target=g["targets"][:,0].astype(int)
        start,valid=valid_trials(lat,dur,target,samples,fs,(1,2) if axis=="LR" else (1,2,3,4))
        # Original Neuroscan values use microvolts per MOABB source reader.
        # Read only physically named channels, no ancillary signal, no rescaling
        # by performance. DC is centered by the existing fixed one-second filter.
        indices=[names.index(x.upper()) for x in dd.CHANNELS]
        ordered=sorted(indices);x=data[:,ordered][:,[ordered.index(k) for k in indices]].T
        raw=mne.io.RawArray(x*1e-6,mne.create_info(list(dd.CHANNELS),fs,"eeg"),verbose="ERROR")
        tr=np.flatnonzero(valid);on=start[valid]
        cur=dd.sample_power(raw,on)
        pre=dd.sample_power(raw,(on[:,None]-np.array([2,1])*fs).ravel()).reshape(-1,2,7,5)
        ref=pre.mean(1)
        if temporal:
            late=np.full_like(cur,np.nan);q=dur[valid]>=2*fs
            if q.any():late[q]=dd.sample_power(raw,on[q]+fs)
        raw.close()
    rec=np.full(len(tr),f"forenzo-{person}-{session}-{mode}"+(f"-R{run:02d}" if run!=1 else "")+("-2D" if axis=="2D" else ""))
    r=dd.make_rows(cur,ref,np.full_like(cur,np.nan),np.full(len(tr),int(mode!="OSA")),
        np.full(len(tr),mode),tr,np.zeros(len(tr),int),person,session,rec,tr/25,"forenzo",np.full(len(tr),run-1,int))
    r["target"]=target[valid]
    if axis=="2D":r["domain"]=np.full(len(tr),"forenzo2d")
    meta=dict(schema=SCHEMA,source=VERSION,checksum=checksum,person=person,session=session,mode=mode,
              annotated_trials=25,eligible_trials=len(tr),too_short=int((dur<fs).sum()),reference="two seconds immediately preceding feedback marker; not neutral rest",
              strict_gate_eligible=False)
    if axis=="2D":meta.update(axis=axis,source_run=run,schema="stability-v80-forenzo-2d-v1")
    if temporal:
        r.update(pre_early=pre[:,0],pre_late=pre[:,1],post_late=late)
        meta.update(schema="temporal-v81-forenzo-v1",temporal="two separate pre-marker seconds and first two complete post-marker seconds where annotated duration permits; pre is not confirmed absence of imagery")
    return r,meta

def prepare(root,cache,download):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    for p in PEOPLE:
        for s in SESSIONS:
            for k in MODES:
                r,meta=extract(p,s,k,root,download);f=cache/f"forenzo-{p}-{s}-{k}.npz"
                np.savez_compressed(f,**r);f.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
                print(p,s,k,meta["eligible_trials"],int(np.isfinite(r["power"]).all((1,2)).sum()),flush=True)

def diagnostic(cache,heads,protected,grid,bands):
    """No calibration or model selection on any new participant or task label.

    Within-person/date/target cross-RUN AUC only; run identity is a perfect
    confound. This explicitly differs from the matched mixed-run primary test.
    """
    rows=[];metadata=[]
    for p in PEOPLE:
        for s in SESSIONS:
            for k in MODES:
                f=Path(cache)/f"forenzo-{p}-{s}-{k}.npz";m=json.loads(f.with_suffix(".json").read_text())
                if m["schema"]!=SCHEMA or m["strict_gate_eligible"] is not False or (m["person"],m["session"],m["mode"])!=(p,s,k):raise ValueError("checkpoint provenance")
                with np.load(f,allow_pickle=False) as z:r={key:z[key] for key in z.files}
                if len(r["y"])!=m["eligible_trials"] or np.unique(r["y"]).tolist()!=[int(k!="OSA")]:raise ValueError("blocked labels")
                rows.append(r);metadata.append(m)
    r=td.concat(rows)
    models={k:heads[k] for k in ("specific","shape_erd","pre","nuisance","nuisance_shape","metadata")}
    models.update(protected_full=protected[1.],conditional_zero=grid[0.],conditional_full=grid[1.])
    models.update(bands)
    scores={k:h.score(r) for k,h in models.items()}
    summary={};details={}
    for mode in ("MI","MIOSA"):
        pool=(r["task"]==mode)|(r["task"]=="OSA")
        q=pool&np.logical_and.reduce([np.isfinite(v) for v in scores.values()])
        metrics={};counts={};date_values={str(s):{} for s in SESSIONS}
        for k,score in scores.items():
            per={};by_date={str(s):[] for s in SESSIONS}
            for p in PEOPLE:
                cell=[]
                for s in SESSIONS:
                    day=[]
                    for t in (1,2):
                        a=q&(r["person"]==p)&(r["session"]==s)&(r["target"]==t)
                        if min((a&(r["y"]==0)).sum(),(a&(r["y"]==1)).sum())>=3:
                            day.append(float(roc_auc_score(r["y"][a],score[a])))
                    if day:
                        cell.extend(day);by_date[str(s)].append(float(np.mean(day)))
                if cell:per[str(p)]=float(np.mean(cell))
            metrics[k]=float(np.mean(list(per.values()))) if per else None;counts[k]=per
            for s,values in by_date.items():date_values[s][k]=float(np.mean(values)) if values else None
        summary[mode]=dict(auc=metrics,date_auc=date_values,windows=int(pool.sum()),paired=int(q.sum()),people=len(counts["specific"]),run_identity_auc=1.,qualified=False)
        details[mode]=counts
    _,_,active=grid[1.].projector.route(r)
    return dict(summary=summary,details=details,records=metadata,windows=len(r["y"]),routed=int(active.sum()),
                gate=False,reason="run identity perfect confound; cue/feedback and target-preview reference not independently neutral")

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,default=ROOT);a.add_argument("--cache",type=Path,default=CACHE);a.add_argument("--prepare",action="store_true");args=a.parse_args()
    prepare(args.root,args.cache,args.prepare)
