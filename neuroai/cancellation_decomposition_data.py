"""Pinned real Go/NoGo features; slow potentials are RP-like, not true voluntary RP.
Fixed cue cutoff +200 ms (button guard 50 ms). No future/post-response input
to prospective probes. Separate descriptive normal-movement response phases.
"""
import argparse,csv,json
from pathlib import Path
from collections import Counter
import numpy as np
from . import suppression_evidence_data as d
from .beta_specificity_data import phase_windows
FIT=tuple(range(13,25)); FRESH=tuple(range(25,37))
NAMES=d.NAMES+("Cz",)
# 4 equal 200 ms means, first segment is the voltage reference.
CENTRAL=(0,1,2,3,4,5,12)

def cue_features(signal,t,previous_end,next_cue,fs=d.FS):
    n=round(.2*fs);a=t-3*n;b=t+n
    if min(a,t-round(.6*fs))<max(0,previous_end) or b>min(len(signal),next_cue):return None
    raw=np.asarray(signal[a:b],float)
    if raw.shape!=(4*n,len(NAMES)) or not np.isfinite(raw).all():return None
    z=raw-np.median(raw[:,:12],axis=1,keepdims=True)
    # Detect truly flat recorded channels before re-referencing; an odd-channel
    # median can be exactly Cz and create an artificial flat channel.
    if np.any(np.ptp(z,axis=0)>250) or np.any(np.ptp(raw,axis=0)<.2):return None
    m=z.reshape(4,n,len(NAMES)).mean(1);slow=m[1:]-m[:1]
    # 500 ms spectra: clean pre-cue reference versus rolling window ending
    # at same guarded cutoff. Rolling spectrum includes the cue, not pure RP.
    ref=d.spectrum(signal[t-round(.6*fs):t-round(.1*fs),:12],fs)
    cur=d.spectrum(signal[b-round(.5*fs):b,:12],fs)
    short=d.spectrum(signal[t:b,:12],fs)
    short_ref=d.spectrum(signal[t-round(.25*fs):t-round(.05*fs),:12],fs)
    if any(x is None for x in (ref,cur,short,short_ref)):return None
    return slow,np.stack([ref,cur,short_ref,short])

def response_slow(signal,response,previous_outcome,next_cue,fs=d.FS):
    # Response-aligned retrospective descriptive trajectory. No sample after
    # the 50ms guard; may straddle the cue, hence not a classic voluntary RP.
    n=round(.2*fs);end=response-round(.05*fs);start=end-3*n
    if start<max(0,previous_outcome) or end>min(len(signal),next_cue):return None
    raw=np.asarray(signal[start:end],float)
    if raw.shape!=(3*n,len(NAMES)) or not np.isfinite(raw).all():return None
    z=raw-np.median(raw[:,:12],axis=1,keepdims=True)
    if np.any(np.ptp(raw,axis=0)<.2) or np.any(np.ptp(z,axis=0)>250):return None
    mean=z.reshape(3,n,len(NAMES)).mean(1)
    return mean[1:]-mean[:1]

def extract(raw_root,manifest,root,ids):
    by={r["path"]:r for r in manifest};root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for p in ids:
        stem=f"sub-{p:03d}/eeg/sub-{p:03d}_task-gonogo_run-01"
        files={s:Path(raw_root)/(stem+s) for s in ("_eeg.vhdr","_eeg.eeg","_events.tsv","_channels.tsv")}
        for s,f in files.items():d.verify(f,by[stem+s])
        names,scale=d.header(files["_eeg.vhdr"].read_text(encoding="utf-8-sig"))
        channels=list(csv.DictReader(files["_channels.tsv"].read_text().splitlines(),delimiter="\t"))
        if [r["name"] for r in channels]!=names or any(r["status"]!="good" for r in channels if r["name"] in NAMES):raise ValueError("channel metadata")
        raw=np.memmap(files["_eeg.eeg"],dtype="<f4",mode="r").reshape(-1,48)
        ix=[names.index(n) for n in NAMES];sig=np.asarray(raw[:,ix],float)*scale[ix]
        st=raw[:,names.index("Status")]*scale[names.index("Status")]
        events,errors=d.trials(files["_events.tsv"].read_text(),st)
        edge=np.r_[True,st[1:]!=st[:-1]]
        cues=np.flatnonzero(np.isin(st,[1,2,3,4])&edge)
        outcomes=np.flatnonzero(np.isin(st,[10,11,20,21,30,31,40,41])&edge)
        slow=[];bands=[];meta=[];counts=Counter();phase=[];pm=[];rs=[]
        # Match within NoGo marker/block, no reuse, before computing scores.
        partner={}
        for block in (1,2):
            held=[i for i,r in enumerate(events) if r[1:4]==(block,1,0)]
            pressed={i for i,r in enumerate(events) if r[1:4]==(block,1,1) and r[4]>=.25}
            for i in held:
                if not pressed:break
                j=min(pressed,key=lambda k:(abs(events[k][5]-events[i][5]),k))
                pressed.remove(j);partner[i]=j;partner[j]=i
        for i,(t,b,nogo,press,rt,order) in enumerate(events):
            key=f"{nogo}:{press}";counts["source_"+key]+=1
            if press and rt<.25:counts["early_"+key]+=1;continue
            k=np.searchsorted(cues,t,side="right");nxt=int(cues[k]) if k<len(cues) else len(sig)
            j=np.searchsorted(outcomes,t,side="left");prev=int(outcomes[j-1]) if j else 0
            w=cue_features(sig,t,prev,nxt)
            if w is None:counts["quality_or_boundary_"+key]+=1;continue
            slow.append(w[0]);bands.append(w[1]);meta.append((b,nogo,press,rt,order));counts["eligible_"+key]+=1
            # Descriptive phase only; paired pseudo-response time for withholding.
            if nogo and i not in partner or not nogo and not press:continue
            r=rt if press else events[partner[i]][4]
            response=t+round(r*d.FS)
            z=phase_windows(sig[:,:12],t,response,nxt)
            if z is None:continue
            pre=d.spectrum(sig[response-round(.25*d.FS):response-round(.05*d.FS),:12],d.FS)
            ref=d.spectrum(sig[t-round(.25*d.FS):t-round(.05*d.FS),:12],d.FS)
            voltage=response_slow(sig,response,prev,nxt)
            if pre is None or ref is None or voltage is None:continue
            phase.append(np.concatenate((z,pre[None],ref[None]),axis=0));rs.append(voltage);pm.append((b,nogo,press,r,order,min(i,partner[i]) if nogo else -1))
        f=root/f"sub-{p:03d}.npz"
        np.savez_compressed(f,slow=np.asarray(slow).reshape(-1,3,len(NAMES)),bands=np.asarray(bands).reshape(-1,4,12,4),meta=np.asarray(meta).reshape(-1,5),phase=np.asarray(phase).reshape(-1,4,12,4),response_slow=np.asarray(rs).reshape(-1,2,len(NAMES)),phase_meta=np.asarray(pm).reshape(-1,6))
        f.with_suffix(".json").write_text(json.dumps(dict(person=p,source=d.SOURCE,counts=dict(counts),errors=errors,hashes={s:by[stem+s]["checksum"] for s in files}),indent=2)+"\n")
        print(p,len(events),len(meta),len(pm),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raw-root",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--fit",action="store_true");a=p.parse_args()
    extract(a.raw_root,json.loads(a.manifest.read_text()),a.output,FIT if a.fit else FRESH)
