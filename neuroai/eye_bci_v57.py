"""New-device exploratory Eye-BCI replay (NEMAR nm000265 v1.0.1).
One physical horizontal EOG channel, BIDS cue labels and BDF clock.
No eye-tracker/video annotations in this derivative; no command policy.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from . import ocular_correction as oc, physio_ocular as po, ocular_correction_audit as audit
from . import relative_state_data as rd, relative_state_benchmark as v55
from . import physio_ocular_benchmark as b, state_trajectory_benchmark as v52
from . import effector_rhythm_data as spectral
from .delayed_intent_benchmark import lock
ROOT=Path("data/physio_v57/eye_bci")
URL="https://data.nemar.org/nm000265/v1.0.1/"
PEOPLE=(2,3)
FS=1000
POLICY=dict(dataset=URL,source_doi="10.1038/s41597-025-04861-9",participants=PEOPLE,run=0,sessions=(0,1,2),
    fit="Session 0 pre-first-cue 1s windows only: top/bottom 40% physical horizontal EOG RMS proxy. Fit regression on high proxy, derive load cutoffs from high/low. NOT instructed eye-only calibration. Train EEG-only motor heads on session0 cues and explicitly labeled cue-off proxy intervals.",
    selection="Session1 out-of-fit scores determine expert Brier routing, no recovery or safety-policy selection.",
    test="Session2 frozen, shared valid trial groups, high EOG proxy from historical pre-cue raw peak-to-peak 90th percentile; no eye-tracker ground truth. No task labels in EOG regression; no across-dataset transfer claim.")

def fetch(row,prepare):
    path=ROOT/"raw"/row["path"]
    if row["bytes_url"]!=URL+row["path"]:raise ValueError("Unpinned data")
    if not path.exists():
        if not prepare:raise FileNotFoundError(path)
        import shutil
        from urllib.request import urlopen
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".part")
        with urlopen(row["bytes_url"],timeout=180) as f,tmp.open("wb") as o:shutil.copyfileobj(f,o,2**20)
        tmp.replace(path)
    alg=row["checksum_algorithm"];h=hashlib.sha1() if alg=="git" else hashlib.new(alg)
    if alg=="git":h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for x in iter(lambda:f.read(2**20),b""):h.update(x)
    if path.stat().st_size!=row["size"] or h.hexdigest()!=row["checksum"]:raise ValueError("Source integrity")
    return path

def signal(person,session,prepare=False):
    import mne
    m=rd.manifest(ROOT,URL);stem=f"sub-{person}/ses-{session}/eeg/sub-{person}_ses-{session}_task-imagery_run-0"
    paths={suffix:fetch(m[stem+suffix],prepare) for suffix in ("_eeg.bdf","_events.tsv","_channels.tsv","_eeg.json")}
    with paths["_channels.tsv"].open(encoding="utf-8-sig") as f:types={a["name"]:a["type"] for a in csv.DictReader(f,delimiter="\t")}
    if types.get("HEO")!="EOG" or any(types.get(k)!="EEG" for k in spectral.CHANNELS):raise ValueError("Physical channel map")
    with paths["_events.tsv"].open(encoding="utf-8-sig") as f:events=list(csv.DictReader(f,delimiter="\t"))
    ts=np.asarray([int(r["sample"]) for r in events]);y=np.asarray([int(r["value"]) for r in events])
    if len(y)!=40 or set(y)!={1,2} or not all(float(r["duration"])==4 and abs(float(r["onset"])*FS-int(r["sample"]))<1e-5 for r in events) or np.any(np.diff(ts)<6000):
        raise ValueError("Unexpected cue protocol")
    raw=mne.io.read_raw_bdf(paths["_eeg.bdf"],verbose="ERROR")
    try:
        if raw.info["sfreq"]!=FS or raw.info["meas_date"] is None:raise ValueError("Native clock")
        ann=raw.annotations
        q=np.isin(ann.description,["left_hand","right_hand"])
        at=np.rint(ann.onset[q]*FS).astype(int);ay=np.where(ann.description[q]=="left_hand",1,2)
        if not np.array_equal(at,ts) or not np.array_equal(ay,y):raise ValueError("BDF/event TSV mismatch")
        x=raw.get_data(picks=list(spectral.CHANNELS))*1e6;e=raw.get_data(picks=["HEO"])*1e6
        date=raw.info["meas_date"].date().toordinal()
    finally:raw.close()
    tick=np.arange((x.shape[1]-FS)//250+1);starts=tick*250;label=np.full(len(tick),-1,int);trial=np.full(len(tick),-1,int)
    pre=(starts>=FS)&(starts+FS<=ts[0]-2000);label[pre]=0;trial[pre]=-2-tick[pre]//20
    for i,(a,k) in enumerate(zip(ts,y,strict=True)):
        q=(starts>=a)&(starts+FS<=a+4000);label[q]=k;trial[q]=i
        # Explicitly cue-OFF proxy, not measured voluntary idle.
        q=(starts>=a-2000)&(starts+FS<=a-250)&(label<0);label[q]=0;trial[q]=i
    row=dict(tick=tick,y=label,trial=trial,phase=np.zeros(len(tick),int),person=f"eye-{person}",date=date,session=session,run=0,domain="eye-bci",state="task")
    return row,x,e,pre,[m[stem+s]["checksum"] for s in paths]

def fixed(model,x,e):
    q=oc.valid(x,e);out=x.copy()
    if model.coef is not None and q.any():
        pred=.75*np.einsum("net,ec->nct",oc.predictor(e[q],FS),model.coef)
        en=np.sum(oc.center(x[q])**2,axis=(1,2));pe=np.sum(pred*pred,axis=(1,2))
        pred*=np.minimum(1,np.sqrt(.25*en/np.maximum(pe,1e-12)))[:,None,None];out[q]-=pred
    return out

def process(source,model):
    row,x,e,pre,_=source;parts={}
    for j in range(0,len(row["tick"]),64):
        starts=row["tick"][j:j+64]*250;u=oc.windows(x,starts,FS);v=oc.windows(e,starts,FS)
        f=fixed(model,u,v);d,p,q,stats=model.apply(u,v)
        entry=dict(adaptive_valid=q,eog_ptp=np.ptp(v,axis=(1,2)),**stats)
        for key,w in (("raw",u),("fixed",f),("dynamic",d),("protected",p)):
            entry[key+"_power"]=oc.power(w,FS,True)
            c=np.full(len(q),np.nan)
            if q.any():c[q]=audit.coupling(po.car(w[q],True),oc.predictor(v[q],FS))
            entry[key+"_coupling"]=c
        for key,w in entry.items():parts.setdefault(key,[]).append(w)
    z={k:np.concatenate(v) for k,v in parts.items()}
    for k in ("raw","fixed","dynamic","protected"):
        a=rd.feature_arrays(z[k+"_power"],np.zeros((len(row["tick"]),1)))
        z[k+"_abs"]=a["motor_abs"];z[k+"_rel"]=a["motor_rel"]
        if k=="raw":z["ok"]=a["ok"]
    return dict(row,**z)

class Proxy:
    def __init__(self,cut,low):self.cut=cut;self.low=low
    def score(self,row):
        a=row["eog_ptp"]
        return np.where(a>=self.cut,.90,np.where(a<=self.low,.40,.65))

def run(out,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"eye-frozen-protocol.json",POLICY)
    for person in PEOPLE:
        src=signal(person,0,prepare);row,x,e,pre,sha=src
        ix=np.flatnonzero(pre&(row["tick"]%4==0));u=oc.windows(x,ix*250,FS);v=oc.windows(e,ix*250,FS)
        q=oc.valid(u,v);u=u[q];v=v[q];r=po.rms_log(v,FS);lo=r<=np.quantile(r,.40);hi=r>=np.quantile(r,.60)
        model=po.AdaptiveOcular.fit_regression(u[hi],v[hi],FS,True).calibrate(v[lo],v[hi])
        if model.coef is None or model.low is None:raise ValueError("Insufficient pre-cue reference")
        ptp=np.ptp(v,axis=(1,2));proxy=Proxy(float(np.quantile(ptp,.90)),float(np.quantile(ptp,.50)))
        a=process(src,model);del src,x,e
        models={k:v55.Motor([a],k) for k in b.HEADS}
        sel=signal(person,1,prepare);s=process(sel,model)
        gate=po.RhythmSelector().fit([(s,models["protected_abs"].score(s),models["protected_rel"].score(s))])
        hist=dict(person=person,source_fit=sha,source_selection=sel[-1],dates=[a["date"],s["date"]],ref_high=int(hi.sum()),ref_low=int(lo.sum()),low=model.low,high=model.high,proxy_high=proxy.cut,proxy_low=proxy.low,selector=gate.metadata())
        if s["date"]<=a["date"]:raise ValueError("Session chronology")
        lock(out/f"eye-{person}-history.json",hist)
        held=signal(person,2,prepare);r=process(held,model)
        if r["date"]<=s["date"]:raise ValueError("Held chronology")
        sc={k:[v.score(r)] for k,v in models.items()}
        for k in ("raw","fixed","dynamic","protected"):sc[k+"_fusion"]=[.5*sc[k+"_abs"][0]+.5*sc[k+"_rel"][0]]
        sc["expert"]=[gate.score(r,sc["protected_abs"][0],sc["protected_rel"][0])]
        mask=[np.logical_and.reduce([np.isfinite(v[0]).all(1) for v in sc.values()])]
        auc={k:{n:v52.auc([r],[v[0].max(1) if j==0 else v[0][:,j-1]],mask,j) for n,j in (("motion",0),("left",1),("right",2))} for k,v in sc.items()}
        result=dict(source=held[-1],held_date=r["date"],trials=40,windows=len(r["tick"]),auc=auc,difficult=b.difficult([r],sc,proxy),physiology=b.physiology([r],proxy))
        lock(out/f"eye-{person}-held.json",result);print("HELD EYE",person,result["difficult"],result["physiology"]["bound_fail"],flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--report",type=Path,default=Path("reports/v5.7.0"));ap.add_argument("--prepare",action="store_true");a=ap.parse_args();run(a.report,a.prepare)
