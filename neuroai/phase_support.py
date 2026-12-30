"""Positivity/common-support diagnostic for prior Fischer cessation data.
No classifier is fit when cue-relative phase makes classes noncomparable.
Source contains externally cued stopping and planned ends in separate tasks,
not spontaneous cancellation. Source data never exported.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .cessation_validation import load_rows
from .termination_validation import SHA

def support(rows,calipers=(.05,.10,.25)):
    a=np.array([x["time"][0] for y,x in rows if y==1],float)
    b=np.array([x["time"][0] for y,x in rows if y==0],float)
    out={"stop":len(a),"planned":len(b),"stop_before_cue":int(np.sum(a<0)),
         "planned_before_cue":int(np.sum(b<0)), "stop_after_cue":int(np.sum(a>=0)),
         "planned_after_cue":int(np.sum(b>=0)),
         "phase_ranges":{"stop":[float(a.min()),float(a.max())] if len(a) else None,
                         "planned":[float(b.min()),float(b.max())] if len(b) else None},"pairs":{}}
    for cal in calipers:
        if not len(a) or not len(b):out["pairs"][str(cal)]=0;continue
        d=np.abs(a[:,None]-b[None,:])
        # Infeasible pairs penalized to prioritize number of feasible matches.
        valid=(d<=cal)&((a[:,None]>=0)==(b[None,:]>=0))
        i,j=linear_sum_assignment(np.where(valid,d,1e6))
        out["pairs"][str(cal)]=int(np.sum(valid[i,j]))
    return out

def run(path):
    p,meta=load_rows(path)
    rows={str(i):support(r) for i,r in p.items()}
    totals={k:sum(z[k] for z in rows.values()) for k in ("stop","planned","stop_before_cue","planned_before_cue","stop_after_cue","planned_after_cue")}
    pairs={k:sum(z["pairs"][k] for z in rows.values()) for k in ("0.05","0.1","0.25")}
    return {"version":"10.0.0","source":"Fischer 2017 retrospective source; non-commercial private research",
        "sha256":SHA,"inventory":meta,"participants":rows,"counts":totals,"matched_pairs":pairs,
        "limits":"Endpoint phase matching only, selected with retrospective motion QC. No common-condition autonomy label and no EEG classifier admission.",
        "neural_admission":False,"operational_admission":False}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=run(a.archive);a.output.write_text(json.dumps(r,indent=2)+"\n");print(r["counts"],r["matched_pairs"],flush=True)
