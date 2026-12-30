"""Audit pinned public IACKD BIDS text metadata, not neural waveforms."""
import argparse,csv,hashlib,json,re
from collections import Counter
from pathlib import Path

def audit(root):
    root=Path(root)
    entries=json.loads((root/"index.json").read_text())
    events=Counter();subjects=set();event_runs=set();channel_runs=set()
    schemas=[];explicit_cancel=Counter();condition=Counter();rows=0
    for item in entries:
        sha=item["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}",sha):raise ValueError("invalid blob id")
        data=(root/sha).read_bytes()
        if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=sha:raise ValueError("blob integrity")
        table=list(csv.DictReader(data.decode("utf-8-sig").splitlines(),delimiter="\t"))
        paths=item["paths"]
        for path in paths:
            if path.endswith("_events.tsv"):
                key=path[:-11]
                if key in event_runs:raise ValueError("duplicate event run")
                event_runs.add(key);subjects.add(path.split("/")[0])
                for row in table:
                    label=row["trial_type"];events[label]+=1;rows+=1
                    if re.search(r"cancel|abort|veto|withhold|stop",label,re.I):explicit_cancel[label]+=1
                    if label=="execution":condition[row["congruency"]]+=1
            elif path.endswith("_channels.tsv"):
                key=path[:-13]
                if key in channel_runs:raise ValueError("duplicate channel run")
                channel_runs.add(key)
            else:raise ValueError("unexpected metadata path")
        if paths[0].endswith("_channels.tsv"):
            types=Counter(r["type"] for r in table)
            emg=[r["name"] for r in table if "EMG" in (r["type"]+" "+r["name"]+" "+r.get("description","")).upper()]
            schemas.append({"run_count":len(paths),"channel_types":dict(types),"emg_named_channels":emg})
    return {"dataset":"IACKD / OpenNeuro ds006840","doi":"10.18112/openneuro.ds006840.v1.0.0",
        "pinned_tree":"dba877f9641bf5b32a02d3e5aace46da03825565","verified_blobs":len(entries),
        "participants":len(subjects),"event_tables":len(event_runs),"channel_tables":len(channel_runs),
        "matched_run_stems":len(event_runs&channel_runs),"event_rows":rows,"event_types":dict(events),
        "execution_conditions":dict(condition),"explicit_stop_or_cancel_labels":dict(explicit_cancel),
        "channel_schemas":schemas,"raw_eeg_loaded":False,"new_classifier_trained":False,
        "autonomous_cancellation_verified":False,"scope":"public text metadata only; congruency and hit are not autonomous cancellation"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(audit(a.root),indent=2)+"\n")
