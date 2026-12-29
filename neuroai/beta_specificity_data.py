"""Fresh held-person Go/NoGo EEG features and post-button phase diagnostics.

Button response is NOT measured movement offset. Withholding is instructed,
not spontaneous cancellation. Post-response data are descriptive only.
"""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from . import suppression_evidence_data as d
FRESH=tuple(range(13,25))

def phase_windows(signal,t,response,next_t,fs=d.FS):
    # Equal-length 500 ms reference and later interval. Neither is a direct
    # measurement of active inhibition or post-movement beta rebound.
    a,b=t-round(.6*fs),t-round(.1*fs)
    c=response+round(.1*fs);e=c+(b-a)
    if a<0 or c<t or e>min(next_t,len(signal)):return None
    ref=d.spectrum(signal[a:b],fs);post=d.spectrum(signal[c:e],fs)
    if ref is None or post is None:return None
    return np.stack((ref,post))

def extract_phases(raw_root,manifest,root,participants=FRESH):
    by={r["path"]:r for r in manifest};root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for p in participants:
        stem=f"sub-{p:03d}/eeg/sub-{p:03d}_task-gonogo_run-01"
        files={s:Path(raw_root)/(stem+s) for s in ("_eeg.vhdr","_eeg.eeg","_events.tsv","_channels.tsv")}
        for s,f in files.items():d.verify(f,by[stem+s])
        names,scale=d.header(files["_eeg.vhdr"].read_text(encoding="utf-8-sig"))
        channels=list(csv.DictReader(files["_channels.tsv"].read_text().splitlines(),delimiter="\t"))
        if [r["name"] for r in channels]!=names or any(r["status"]!="good" for r in channels if r["name"] in d.NAMES):raise ValueError("channel metadata")
        raw=np.memmap(files["_eeg.eeg"],dtype="<f4",mode="r").reshape(-1,48)
        ix=[names.index(n) for n in d.NAMES];signal=np.asarray(raw[:,ix],float)*scale[ix]
        events,errs=d.trials(files["_events.tsv"].read_text(),raw[:,names.index("Status")]*scale[names.index("Status")])
        # All physical stimulus triggers, including rejected/unpaired events,
        # are used as the boundary so windows never overlap next cue.
        status=raw[:,names.index("Status")]*scale[names.index("Status")]
        stim=np.flatnonzero(np.isin(status,[1,2,3,4]) & np.r_[True,status[1:]!=status[:-1]])
        x=[];meta=[];counts=Counter()
        # Each correctly withheld trial pairs with nearest unused commission
        # in the same block; use that trial's real RT as pseudo-response time.
        # Exact matched timings are not actual movement times for withholding.
        partner={}
        for block in (1,2):
            hold=[i for i,r in enumerate(events) if r[1:4]==(block,1,0)]
            press={i for i,r in enumerate(events) if r[1:4]==(block,1,1) and r[4]>=.25}
            for i in hold:
                if not press:break
                j=min(press,key=lambda k:(abs(events[k][5]-events[i][5]),k))
                press.remove(j);partner[i]=j;partner[j]=i
        for i,(t,b,nogo,pressed,rt,order) in enumerate(events):
            if pressed and rt<.25:continue
            if nogo and i not in partner:continue
            if not nogo and not pressed:continue
            actual_rt=rt if pressed else events[partner[i]][4]
            j=np.searchsorted(stim,t,side="right")
            end=int(stim[j]) if j<len(stim) else len(signal)
            z=phase_windows(signal,t,t+round(actual_rt*d.FS),end)
            if z is None:continue
            pair=min(i,partner[i]) if nogo else -1
            x.append(z);meta.append((b,nogo,pressed,actual_rt,order,pair))
            counts[f"{nogo}:{pressed}"]+=1
        f=root/f"sub-{p:03d}.npz";np.savez_compressed(f,x=np.asarray(x).reshape(-1,2,len(d.NAMES),4),meta=np.asarray(meta).reshape(-1,6))
        f.with_suffix(".json").write_text(json.dumps(dict(source=d.SOURCE,person=p,counts=dict(counts),errors=errs,scope="descriptive post-button or pseudo-response phase only"),indent=2)+"\n")
        print("phase",p,dict(counts),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raw-root",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--root",type=Path,required=True);a=p.parse_args()
    m=json.loads(a.manifest.read_text())
    d.extract(a.raw_root,m,a.root/"cue",FRESH)
    extract_phases(a.raw_root,m,a.root/"phase")
