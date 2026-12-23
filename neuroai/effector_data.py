"""v4.7 data access: original v4.6 replay plus two unused Zhou dates.
The latter are same-person date confirmation, not new-person evidence.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import delayed_intent_data as d
from . import delayed_intent as old

CONFIRM_IDS=(8,9,10,11,12)
CONFIRM_DATES=(3,4)  # zero-based sessions: experimental days 4 and 5
# Metadata-only preflight before fitting: overlapping 5 s event intervals.
EXCLUDED={(10,4,2):"Overlapping trial durations"}
SCHEMA="effector-v47-uses-v46-verified-window-schema"

def confirm_records(include_excluded=False):
    for p in CONFIRM_IDS:
        for day in CONFIRM_DATES:
            for run in range(3):
                if not include_excluded and (p,day,run) in EXCLUDED:continue
                prefix=f"sub-{p}/ses-{day}/eeg/sub-{p}_ses-{day}_task-imagery_run-{run}"
                yield "confirm","zhou",p,day,run,prefix

def prepare_confirmation(download=True):
    m=d.manifest("zhou")
    def one(r):print("ready",d.prepare(r,m,download),flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(one,confirm_records()))

def load_group(group,dates=None):
    rr=list(confirm_records()) if group=="confirm" else [r for r in d.records() if r[0]==group]
    if dates is not None:rr=[r for r in rr if r[3] in dates]
    if not rr:raise ValueError("Unknown group")
    man={k:d.manifest(k) for k in {r[1] for r in rr}}
    rows=[]
    for rec in rr:
        _,domain,p,date,run,_=rec
        r=d.load(rec,man[domain])
        r.update(person=f"{domain}-{p}",domain=domain,date=date,run=run)
        rows.append(r)
    return sorted(rows,key=lambda r:(r["person"],r["date"],r["run"]))

def divide(rows):
    cal=[r for r in rows if r["date"]==0]
    later=[r for r in rows if r["date"]!=0]
    return cal,later

def split_first_date(rows):
    """Chronological train/threshold split. Never use held runs in a model."""
    fit=[];val=[]
    for p in sorted({r["person"] for r in rows}):
        z=sorted([r for r in rows if r["person"]==p],key=lambda r:r["run"])
        if any(r["date"]!=0 for r in z):raise ValueError("Personal calibration must be first date")
        if len(z)<2:continue
        n=2 if len(z)>=5 else 1
        fit.extend(z[:-n]);val.extend(z[-n:])
    return fit,val

def profiles(rows):
    out={}
    for p in sorted({r["person"] for r in rows}):
        a=[r for r in rows if r["person"]==p]
        out[p]=old.personal_profile(np.concatenate([r["x"] for r in a]),np.concatenate([r["y"] for r in a]),np.concatenate([r["ok"] for r in a]))
    return out

def normalized(rows,refs):
    out=[]
    for r in rows:
        p=refs.get(r["person"])
        # Only the provided first-date reference, no target-date label usage.
        if p is None:out.append(dict(r,ok=np.zeros_like(r["ok"]),x=np.zeros_like(r["x"])))
        else:out.append(dict(r,x=old.normalize(r["x"],p),ok=r["ok"].copy()))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cached-raw",action="store_true")
    prepare_confirmation(not p.parse_args().cached_raw)
