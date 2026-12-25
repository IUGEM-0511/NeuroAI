"""Independent EYE-EEG natural reading event-timing diagnostic.

Raw Eyelink messages and EEG triggers verify an affine clock on alternating
anchors. Physical lateral orbital and frontal-infraorbital differential
signals; frontal scalp contributors excluded from EEG regression targets.
Short event epochs serve only as descriptive transfer/latency evaluation,
not correction or motor-command authorization.
"""
from pathlib import Path
import argparse,hashlib,zipfile,re
import numpy as np
from . import ocular_events as ev, ocular_correction as oc, source_demix as dm
from .cognitive_safety_data import BNCI_CHANNELS
from .delayed_intent_benchmark import lock
URL="https://www.eyetracking-eeg.org/testdata/reading.zip"
SHA="54dd72106c5d019f7bd95d18a3a613a18f5be72f929f9aa87da5036e90544651"
NAMES=("F3","F4","F7","F8",*BNCI_CHANNELS)
POLICY=dict(source=URL,sha256=SHA,scope="one person reading, no imagery, source offline bandpass; optically labeled left-eye saccades/blinks, explicit physical lateral LO1-LO2 and bilateral Fp-IO derivations; Fp1/Fp2 not targets",
    partitions="chronological 60% fit /20% tune /20% held by independent anchor support; disjoint 0.5s epochs, one unambiguous event; >=4 events for exploratory template in each historical fit and tune (NOT correction approval) and held counts reported; no threshold/correction promotion",
    timing="source 20 repeated EEG trigger 3 and EyeLink MYKEYWORD messages; alternating-anchor validation; no extrapolation; optical shape signed pixel step or annotation pulse, actual event onset/duration; finite, independently observed gaze flanks; pupil validity only if pupil stream is present; fixed 150 ms shifted placebo, lag ±60ms; descriptive crossmodal association, not causal isolation")
def read(zip_path):
    import mne
    p=Path(zip_path)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:raise ValueError("Pinned archive checksum")
    root=p.parent/"reading_verified";root.mkdir(exist_ok=True)
    members=("reading_eeg.fdt","reading_eeg.set","reading_eyelink.asc")
    with zipfile.ZipFile(p) as z:
        if set(z.namelist())!=set(members):raise ValueError("Unexpected archive members")
        for f in members:(root/f).write_bytes(z.read(f))
    raw=mne.io.read_raw_eeglab(root/members[1],verbose="ERROR")
    fs=int(raw.info["sfreq"])
    if fs!=512 or not set((*NAMES,"Fp1","Fp2","LO1","LO2","IO1","IO2")).issubset(raw.ch_names):raise ValueError("Verified montage")
    x=raw.get_data(picks=list(NAMES))*1e6
    v=raw.get_data(picks=["LO1","LO2","Fp1","IO1","Fp2","IO2"])*1e6
    e=np.stack([v[0]-v[1],v[2]-v[3],v[4]-v[5]])
    anchors=raw.annotations.onset[raw.annotations.description=="3"];raw.close()
    ts=[];g=[];events=[];msgs=[]
    for line in (root/members[2]).open(encoding="latin1"):
        q=line.split()
        if not q:continue
        if q[0]=="MSG" and len(q)>=4 and q[2:4]==["MYKEYWORD","3"]:msgs.append(int(q[1])/1000)
        elif q[0]=="EBLINK" and q[1]=="L":events.append((int(q[2])/1000,int(q[3])/1000,1,1.))
        elif q[0]=="ESACC" and q[1]=="L":
            try:a,b,c,d=map(float,q[5:9]);dx=c-a;dy=d-b
            except ValueError:dx=dy=np.nan
            if np.isfinite(dx+dy) and max(abs(dx),abs(dy))<15:continue
            k=2 if abs(dx)>=20 and abs(dx)>=1.8*abs(dy) else 3 if abs(dy)>=20 and abs(dy)>=1.8*abs(dx) else -1
            events.append((int(q[2])/1000,int(q[3])/1000,k,dx if k==2 else dy if k==3 else 0.))
        elif q[0].isdigit() and len(q)>=7:
            ts.append(int(q[0])/1000)
            try:g.append([float(q[j]) for j in (1,2,3)])
            except ValueError:g.append([np.nan]*3)
    coeff,clock=ev.clock(msgs,anchors);t=np.polyval(coeff,np.asarray(ts));g=np.asarray(g)
    if np.any(np.diff(t)<=0):raise ValueError("Nonmonotonic optical samples")
    # Left-eye event interval only; overlapping blink has priority and
    # overlapping ambiguous saccades excluded. Pupil/gaze flanks corroborate.
    events=[(float(np.polyval(coeff,a)),float(np.polyval(coeff,b)),k,float(amp)) for a,b,k,amp in events]
    events=[v for v in events if not (v[2]!=1 and any(k==1 and a<v[1] and b>v[0] for a,b,k,_ in events))]
    # Distributed demonstration has a zero-filled pupil column throughout.
    # This is missing pupil data, not a zero pupil measurement; use finite
    # measured gaze only in this descriptive diagnostic, and disclose it.
    pupil_available=bool(np.any(g[:,2]>0))
    valid=np.isfinite(g[:,:2]).all(1)&(g[:,:2]!=0).any(1)
    if pupil_available:valid&=np.isfinite(g[:,2])&(g[:,2]>0)
    clock["pupil_available"]=pupil_available
    lo,hi=clock["support"];n=fs//2;window=[];last=-np.inf
    for a,b,k,amp in sorted(events):
        if k<=0 or not .008<=b-a<=.30:continue
        start=round(((a+b)/2-.25)*fs)/fs;end=start+.5
        if start<max(lo,last) or end>hi or end>x.shape[1]/fs:continue
        if sum(c<end+.015 and d>start-.015 for c,d,_,_ in events)!=1:continue
        l,r=np.searchsorted(t,[start,end]);tt=t[l:r]
        if len(tt)<450 or tt[0]-start>.005 or end-tt[-1]>.005 or np.max(np.diff(tt),initial=0)>.010:continue
        flank1=(t>=a-.06)&(t<a-.01);flank2=(t>b+.01)&(t<=b+.06)
        if not flank1.sum() or not flank2.sum() or min(valid[flank1].mean(),valid[flank2].mean())<.75:continue
        if valid[l:r].mean()<(.45 if k==1 else .85):continue
        grid=start+np.arange(n)/fs
        z=np.exp(-.5*((grid-(a+b)/2)/max((b-a)/2,.035))**2) if k==1 else np.clip((grid-a)/(b-a),0,1)*np.clip(amp/100,-5,5)
        q=round(start*fs);xx=x[:,q:q+n];ee=e[:,q:q+n]
        if not oc.valid(xx[None],ee[None])[0]:continue
        window.append((start,k,xx,ee,z));last=end
    if not window:raise ValueError("No eligible optical events")
    return fs,dict(start=np.array([w[0] for w in window]),opt=np.array([w[1] for w in window]),x=np.stack([w[2] for w in window]),e=np.stack([w[3] for w in window]),trace=np.stack([w[4] for w in window])),clock

def run(path,out):
    out.mkdir(exist_ok=True,parents=True);lock(out/"reading-protocol.json",POLICY)
    fs,r,clock=read(path);lo,hi=clock["support"];b1=lo+.6*(hi-lo);b2=lo+.8*(hi-lo);s=r["start"]
    select=lambda a,b,k:{j:v[(s>=a)&(s+.5<=b)&(r["opt"]==k)] for j,v in r.items()}
    result={}
    frozen={}
    def pred_opt(v):return dm.lagbank(oc.predictor(v["trace"][:,None],fs)[:,0],fs)
    for k in (1,2,3):
        f,t=select(lo,b1,k),select(b1,b2,k)
        counts=[len(f["opt"]),len(t["opt"])]
        if min(counts)<4:
            frozen[k]=dict(counts=counts,ready=False,reason="insufficient historical descriptive events");continue
        ef,et=oc.predictor(f["e"],fs),oc.predictor(t["e"],fs)
        coef=dm._ridge(pred_opt(f).transpose(0,2,1),ef.transpose(0,2,1))
        p=np.einsum("nlt,le->net",pred_opt(t),coef);corr=np.median(dm.correlation(et,p),0)
        sham=np.median(dm.correlation(et,dm.shift(p,round(.15*fs))),0);j=int(np.argmax(corr-sham))
        px=np.einsum("nlt,le->net",pred_opt(f),coef)[:,j]
        bank=dm.lagbank(px,fs);xf=oc.predictor(f["x"],fs)
        w=np.einsum("nlt,nct->lc",bank,xf)/np.maximum(np.sum(bank*bank,axis=(0,2))[:,None],1)
        # Lag and sign selected in historical fit, never on held events.
        lag=np.argmax(abs(w)*np.sqrt(np.sum(bank*bank,axis=(0,2)))[:,None],0)
        weights=w[lag,np.arange(len(NAMES))]
        frozen[k]=dict(counts=counts,ready=True,source=j,tune_corr=float(corr[j]),tune_placebo=float(sham[j]),lags_ms=[dm.LAGS_MS[l] for l in lag],weights=weights.tolist())
        result[k]=(coef,j,lag,weights)
    lock(out/"reading-freeze.json",dict(clock=clock,types=frozen))
    held={}
    for k in (1,2,3):
        h=select(b2,hi,k);n=len(h["opt"])
        a=dict(events=n,exploratory_ready=k in result)
        if n and k in result:
            coef,j,lag,w=result[k];p=np.einsum("nlt,le->net",pred_opt(h),coef)[:,j]
            u=oc.predictor(h["e"],fs)[:,j];x=oc.predictor(h["x"],fs)
            z=dm.lagbank(p,fs)[:,lag,:]*w[None,:,None]
            sh=dm.shift(p,round(.15*fs));zs=dm.shift(z,round(.15*fs))
            a.update(eog_corr=float(np.median(dm.correlation(u,p))),eog_placebo=float(np.median(dm.correlation(u,sh))),eeg_corr=np.median(dm.correlation(x,z),0).tolist(),eeg_placebo=np.median(dm.correlation(x,zs),0).tolist())
        held[str(k)]=a
    res=dict(total=len(s),labels={str(k):int((r["opt"]==k).sum()) for k in (1,2,3)},clock=clock,held=held,scope="descriptive only, no correction or clean-source truth")
    lock(out/"reading-held.json",res);print("READING HELD",res,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("--report",type=Path,default=Path("reports/v6.1.0"));a=p.parse_args();run(a.archive,a.report)
