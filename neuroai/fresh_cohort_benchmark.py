"""v2.8 independent PhysioNet/AlexMI replay and portable log-covariance alignment.

Fresh people are never used for classifier fitting, cutoff selection, or
source audit. Standalone v2.7 hands, not its full personalized command stack.
"""
import argparse,hashlib,json,shutil,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from time import perf_counter
import numpy as np
from scipy.signal import resample_poly
import mne
from .command_data import CHANNELS,THREE,RATE,WINDOW,STEP,A_IX,epochs_at,quality,runs,stream_truth,download_dataset
from .robust_activity import floor_spectral,mixed_artifact
from . import transfer_risk as tr
from . import portable_alignment as pa
from .mi_dataset import URL as PHYS_URL,fetch as fetch_old
from .transfer_risk_benchmark import external_eval
from .command_benchmark import write

FRESH=tuple(range(37,50));ALEX=tuple(range(1,9))
ALEX_URL="https://data.nemar.org/nm000138/v1.0.2/sourcedata/"
CONTROL="benchmarks/v2.7.0/metrics.json"
CONTROL_COMMIT="a4f481883031729905d99755d742fc308a1b17fb"
THREE_IX=[CHANNELS.index(c) for c in THREE]

def new_files(cache):
    cache=Path(cache)
    return [(cache/"physionet_mi"/f"S{s:03d}R{r:02d}.edf",f"{PHYS_URL}/S{s:03d}/S{s:03d}R{r:02d}.edf","PhysioNet",s,r) for s in FRESH for r in tr.RUNS]+[
        (cache/"alexmi"/f"subject{s}.raw.fif",f"{ALEX_URL}subject{s}.raw.fif","AlexMI",s,1) for s in ALEX]

def fetch_new(cache):
    def one(job):
        p,u,*_=job;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():return p
        for i in range(4):
            try:
                tmp=p.with_suffix(".download")
                with urlopen(u,timeout=120) as r,tmp.open("wb") as f:shutil.copyfileobj(r,f)
                if tmp.stat().st_size<100000:raise ValueError("Short EEG file.")
                tmp.replace(p);return p
            except OSError:
                if i==3:raise
                time.sleep(2+i)
    with ThreadPoolExecutor(max_workers=6) as p:return list(p.map(one,new_files(cache)))

def portable_record(w,truth,ends,rate,first,person,run):
    ok=quality(w);prefix,score=pa.prefix_masks(ends,rate,first)
    if not ok.any():raise ValueError("No quality-valid windows.")
    return dict(person=person,run=run,truth=truth,ok=ok,prefix=prefix,scored=score,cov=pa.covariances(w[ok]))

def align_person(rows):
    # Fit only from fixed chronological prefix; sample masks are signal-only.
    first=rows[0];ref=pa.reference(first["cov"][first["prefix"][first["ok"]]])
    out=[]
    for r in rows:
        s=r["scored"];ix=s[r["ok"]];c=r["cov"][ix];ok=r["ok"][s]
        out.append(dict(person=r["person"],run=r["run"],truth=r["truth"][s],ok=ok,raw=pa.features(c),aligned=pa.features(c,ref)))
    return out

def old_hand(w,ok,y,s,r):
    return dict(person=s,run=r,truth=y,ok=ok,hand=floor_spectral(w[ok]))

def bnci(cache,s):
    """Exact v2.7 hand spectral training rows (including same seeded T1–3
    augmentation); portable branch uses original recordings only."""
    rows=[];port=[];rng=np.random.default_rng(17100+s);mixrng=np.random.default_rng(19100+s)
    for run,(_,signal,starts,labels,bad) in enumerate(runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"),1):
        if run>3:break
        ends=np.arange(WINDOW,len(signal)+1,STEP);w=epochs_at(signal,ends,A_IX);ok=quality(w)
        truth=stream_truth(ends,starts,labels,bad)
        port.append(portable_record(w[:,THREE_IX],truth,ends,RATE,run==1,s,run))
        truth=truth.copy();truth[~ok]=-1
        rows.append(old_hand(w,ok,truth,s,run))
        sd=10. if run==1 else float(rng.uniform(5,15))
        for noise in (rng.normal(0,sd,(len(signal),len(A_IX))),mixed_artifact(len(signal),mixrng)):
            x=signal.copy();x[:,A_IX]+=noise
            nw=epochs_at(x,ends,A_IX);rows.append(old_hand(nw,quality(nw),truth,s,run))
    if len(rows)!=9:raise ValueError("Expected three T runs x three conditions.")
    return tr.feature_rows(rows),align_person(port)

def native_windows(x,rate):
    width=int(1.5*rate);step=int(.5*rate)
    ends=np.arange(width,x.shape[1]+1,step)
    native=x[:,ends[:,None]-width+np.arange(width)].transpose(1,0,2)
    from math import gcd
    g=gcd(int(rate),RATE)
    w=resample_poly(native,RATE//g,int(rate)//g,axis=-1).astype(np.float32)
    if w.shape[-1]!=WINDOW:raise ValueError("Window resampling mismatch.")
    return ends,w

def event_truth(ends,rate,events):
    """Events (start,stop,label) in native samples. Guard 0.5s after imagery
    onset, require whole completed 1.5s window inside stable annotation."""
    y=np.full(len(ends),-1,int);width=int(1.5*rate)
    for start,stop,label in events:
        take=(ends-width>=start+(int(.5*rate) if label!=0 else 0))&(ends<=stop)
        if (y[take]>=0).any():raise ValueError("Overlapping event labels.")
        y[take]=label
    return y

def physio(cache,s):
    old=[];ports=[]
    for run in tr.RUNS:
        p=Path(cache)/"physionet_mi"/f"S{s:03d}R{run:02d}.edf"
        r=mne.io.read_raw_edf(p,preload=True,verbose="ERROR");ch={c.rstrip(".").upper():c for c in r.ch_names}
        if r.info["sfreq"]!=160 or not all(c.upper() in ch for c in CHANNELS):raise ValueError("Bad EDF metadata.")
        x=r.get_data(picks=[ch[c.upper()] for c in CHANNELS])*1e6;ends,w=native_windows(x,160)
        events=[]
        for onset,dur,desc in zip(r.annotations.onset,r.annotations.duration,r.annotations.description):
            if desc not in ("T0","T1","T2"):raise ValueError("Bad EDF label.")
            events.append((round((onset-r.first_time)*160),round((onset+dur-r.first_time)*160),int(desc[1])))
        y=event_truth(ends,160,events)
        if not all((y==c).any() for c in (0,1,2)):raise ValueError("Missing EDF label.")
        old.append(old_hand(w,quality(w),y,s,run));ports.append(portable_record(w[:,THREE_IX],y,ends,160,run==4,s,run))
    return old,align_person(ports)

def alex(cache,s):
    p=Path(cache)/"alexmi"/f"subject{s}.raw.fif";r=mne.io.read_raw_fif(p,preload=True,verbose="ERROR")
    if r.info["sfreq"]!=512 or not all(c in r.ch_names for c in THREE):raise ValueError("Bad AlexMI montage/rate.")
    ev=mne.find_events(r,stim_channel="Stim",shortest_event=1,verbose="ERROR")
    if not all((ev[:,2]==c).sum()==20 for c in (2,3,4)):raise ValueError("Bad AlexMI event counts.")
    ends,w=native_windows(r.get_data(picks=list(THREE))*1e6,512)
    # Published mapping: 2 right hand, 3 both feet, 4 rest; code 1 is trial start, not task.
    events=[(int(t-r.first_samp),int(t-r.first_samp+3*512),{2:2,3:3,4:0}[int(c)]) for t,_,c in ev if c in (2,3,4)]
    y=event_truth(ends,512,events)
    return align_person([portable_record(w,y,ends,512,True,s,1)])

def block(r,method):
    return tr.feature_rows([{**q,"hand":q[method]} for q in r])

def flatten(groups):return [r for g in groups for r in g]

def scored(groups,models):
    out=[]
    for r in flatten(groups):
        out.append({**{k:r[k] for k in ("person","run","truth")},**{m:tr.scores(h,r[m],r["ok"]) for m,h in models.items()}})
    return out

def evaluate_new(records,frozen,checked):
    curves={m:[pa.evaluate(records,m,q) for q in pa.GRID] for m in ("raw","aligned")}
    q=frozen["selected"]
    # This is a diagnostic paired screen, not a physical command policy.
    chosen=pa.evaluate(records,"aligned",q) if q is not None else None
    empirical=chosen if checked["empirical"] else pa.evaluate(records,"raw",pa.BASE_THRESHOLD)
    statistical=chosen if checked["statistical"] else pa.evaluate(records,"raw",pa.BASE_THRESHOLD)
    return dict(curves=curves,paired_fixed=pa.paired(records,pa.BASE_THRESHOLD),
        paired_selected=pa.paired(records,q) if q is not None else None,selected_diagnostic=chosen,
        empirical=empirical,statistical=statistical)

def data_manifest(cache):
    records=[]
    for p,u,domain,s,r in new_files(cache):
        b=p.read_bytes();records.append(dict(dataset=domain,subject=s,run=r,filename=p.name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),url=u,split="fresh_test"))
    return dict(records=records,physionet_subjects=list(FRESH),alexmi_subjects=list(ALEX),
        physionet_source=PHYS_URL,alexmi_source=ALEX_URL,alexmi_license="CC-BY-SA-4.0; raw data not redistributed; see source citation.")

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",default="data");ap.add_argument("--workers",type=int,default=4);ap.add_argument("--preloaded",action="store_true");ap.add_argument("--output",default="reports/v2.8.0/metrics.json");a=ap.parse_args()
    start=perf_counter();hist=json.loads(Path(CONTROL).read_text());assert hist["version"]=="2.7.0"
    assert not set(FRESH)&set((*tr.TRAIN,*tr.AUDIT,*tr.TEST,*range(50,110)))
    if not a.preloaded:download_dataset(a.cache,"a");fetch_old(a.cache);fetch_new(a.cache)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        b=list(pool.map(lambda s:bnci(a.cache,s),range(1,10)))
        train=list(pool.map(lambda s:physio(a.cache,s),tr.TRAIN))
        dev=list(pool.map(lambda s:physio(a.cache,s),tr.TEST))
        audit=list(pool.map(lambda s:physio(a.cache,s),tr.AUDIT))
    # Exact same v2.7 standalone spectral heads; verify previously published cohort.
    bb=[r[0] for r in b];pp=[tr.feature_rows(r[0]) for r in train]
    old_models=dict(bnci_only=tr.fit_heads(bb,[1/len(bb)]*len(bb)),physionet_only=tr.fit_heads(pp,[1/len(pp)]*len(pp)),combined=tr.fit_heads(bb+pp,[.5/len(bb)]*len(bb)+[.5/len(pp)]*len(pp)))
    old_dev=external_eval(flatten([r[0] for r in dev]),old_models)
    if old_dev!=hist["external_held_imagery"]:raise ValueError("v2.7 standalone historical control mismatch.")
    print("Exact v2.7 historical standalone controls reproduced",flush=True)
    models={}
    for m in ("raw","aligned"):
        bn=[block(r[1],m) for r in b];ph=[block(r[1],m) for r in train]
        models[m]=tr.fit_heads(bn+ph,[.5/len(bn)]*len(bn)+[.5/len(ph)]*len(ph))
    # v2.7 held S031–036 now development only; S019–030 prior audit for independent
    # candidate verification; freeze all before reading any fresh test EEG.
    dev_score=scored([r[1] for r in dev],models);frozen=pa.select(dev_score)
    audit_score=scored([r[1] for r in audit],models);checked=pa.audit(audit_score,frozen)
    print("Frozen alignment policy",json.dumps(frozen),json.dumps(checked),flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        fresh=list(pool.map(lambda s:physio(a.cache,s),FRESH));alexgroups=list(pool.map(lambda s:alex(a.cache,s),ALEX))
    old_fresh=external_eval(flatten([r[0] for r in fresh]),old_models)
    portable=dict(physionet=evaluate_new(scored([r[1] for r in fresh],models),frozen,checked),
                  alexmi=evaluate_new(scored(alexgroups,models),frozen,checked))
    manifest=data_manifest(a.cache)
    d=dict(version="2.8.0",control_commit=CONTROL_COMMIT,control_sha256=hashlib.sha256(Path(CONTROL).read_bytes()).hexdigest(),
        fresh_data=dict(physionet_people=len(FRESH),alexmi_people=len(ALEX),recordings=len(manifest["records"]),bytes=sum(r["bytes"] for r in manifest["records"])),
        old_control_exact=True,old_fresh_physionet=old_fresh,
        portable=portable,policy=dict(frozen=frozen,checked=checked,base_threshold=pa.BASE_THRESHOLD,alpha=pa.ALPHA,budget=pa.BUDGET,prefix_seconds=pa.PREFIX_SECONDS),
        training=dict(bnci_people=len(bb),physionet_people=len(pp),bnci_v27_rows=sum(len(y) for _,y in bb),physionet_v27_rows=sum(len(y) for _,y in pp),
        portable_bnci_rows=sum(len(block(r[1],"raw")[1]) for r in b),portable_physionet_rows=sum(len(block(r[1],"raw")[1]) for r in train)),
        wall_seconds=perf_counter()-start)
    p=Path(a.output);p.parent.mkdir(parents=True,exist_ok=True);write(p,d);write(p.parent/"fresh_manifest.json",manifest)
    print("v2.8 complete",json.dumps(d["fresh_data"]),round(d["wall_seconds"],1),flush=True)
    for name,rows in old_fresh.items():print("v2.7 fresh",name,next(r for r in rows if r["threshold"]==.7),flush=True)
    for domain,q in portable.items():print("Portable",domain,[(m,[(z["threshold"],z["correct_right"],z["false_right"],z["true_right"]) for z in v]) for m,v in q["curves"].items()],flush=True)
if __name__=="__main__":main()
