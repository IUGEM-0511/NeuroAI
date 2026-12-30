"""Metadata-only admissibility audit of NEMAR nm001604 event tables.

No event end is assumed to be a voluntary cancellation or actual cessation.
No EEG/EMG/IMU waveforms are accessed or classified. Preserve original
event-row order and duplicates; sample alignment only checks metadata.
"""
import argparse,csv,hashlib,json,math
from collections import Counter
from pathlib import Path

START_CODES=("0","2","10","3","11","4","5","6","8","7","9")
WALK_END=("2e","10e")

def audit(directory):
    directory=Path(directory)
    schema=json.loads((directory/"task-locomotion_events.json").read_text())
    declared=schema["trial_type"]["Levels"]
    if not set(START_CODES).issubset(declared):raise ValueError("unexpected event schema")
    files=sorted(directory.glob("*_events.tsv"))
    if not files:raise ValueError("no event files")
    total=Counter();groups={};checks=Counter();hashes={}
    for p in files:
        cohort="healthy" if p.name.startswith("sub-hc") else "stroke" if p.name.startswith("sub-st") else "unknown"
        g=groups.setdefault(cohort,{"recordings":0,"events":Counter()});g["recordings"]+=1
        hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        previous=-1;previous_row=None
        with p.open(newline="") as f:
            for row in csv.DictReader(f,delimiter="\t"):
                code=row["trial_type"];onset=float(row["onset"]);sample=int(row["sample"])
                if code not in declared or not math.isfinite(onset) or sample<0:raise ValueError("invalid row")
                total[code]+=1;g["events"][code]+=1
                checks["rows"]+=1;checks["nonmonotone"]+=int(sample<previous)
                checks["sample_time_inconsistency"]+=int(abs(onset*1000-sample)>1e-6)
                checks["nonzero_duration"]+=int(float(row["duration"])!=0)
                checks["consecutive_identical"]+=int(row==previous_row)
                previous=sample;previous_row=row
    return {"source":"NEMAR nm001604, DOI 10.82901/nemar.nm001604","recordings":len(files),
        "checks":dict(checks),"code_counts":dict(total),"cohorts":groups,
        "walking_end_markers":sum(total[c] for c in WALK_END),
        "all_task_end_markers":sum(n for c,n in total.items() if c.endswith("e") and c!="0e"),
        "autonomous_cancel_labels":0,"ordinary_end_observations_verified_from_waveforms":0,
        "admission":False,"reason":"No explicit autonomous cancellation category; end markers only, not physiological or decision-ground-truth; no raw signals evaluated.",
        "schema_sha256":hashlib.sha256((directory/"task-locomotion_events.json").read_bytes()).hexdigest(),
        "file_sha256":hashes}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(audit(a.directory),indent=2)+"\n")
