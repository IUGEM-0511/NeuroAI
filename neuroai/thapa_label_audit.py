"""Audit pinned public Thapa2025 BIDS text metadata, not waveforms."""
import argparse,csv,hashlib,json,re
from collections import Counter
from pathlib import Path
TREE="1fbe50d0eb8e13ae1347992e37be7a525aa0661e"
CANCEL=re.compile(r"cancel|abort|veto|withhold|stop|inhibit",re.I)
TARGET=re.compile(r"Tgt[1-4]$")
def audit(root):
    root=Path(root);entries=json.loads((root/"index.json").read_text())
    runs={};src={};channels={};schema=[];subjects=set();sessions=set();events=Counter();source_events=Counter();positive=Counter();trial_structure=Counter()
    for item in entries:
        sha=item["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}",sha):raise ValueError("invalid blob")
        data=(root/sha).read_bytes()
        if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=sha:raise ValueError("blob integrity")
        table=list(csv.DictReader(data.decode("utf-8-sig").splitlines(),delimiter="\t"))
        paths=item["paths"]
        for path in paths:
            match=re.search(r"sub-(\d+)_ses-(\d+)_task-[^/]+_run-(\d+)_(events|channels)\.tsv$",path)
            if not match:raise ValueError("unexpected path")
            sub,ses,run=map(int,match.groups()[:3]);source=path.startswith("sourcedata/")
            key=(sub,ses-1 if source else ses,run-1 if source else run)
            if match[4]=="channels":
                if source or key in channels:raise ValueError("duplicate/unexpected channel run")
                channels[key]=sha
            else:
                group=src if source else runs
                if key in group:raise ValueError("duplicate event run")
                labels=[r["trial_type"] for r in table];group[key]=[(r["trial_type"],float(r["onset"])) for r in table if TARGET.fullmatch(r["trial_type"])]
                (source_events if source else events).update(labels)
                positive.update(x for x in labels if CANCEL.search(x))
                if source:
                    count=None
                    for label in labels:
                        if label=="trial_start":
                            if count is not None:trial_structure["unclosed_start"]+=1
                            count=0
                        elif TARGET.fullmatch(label):
                            if count is None:trial_structure["target_outside_trial"]+=1
                            else:count+=1
                        elif label=="trial_end":
                            if count is None:trial_structure["end_without_start"]+=1
                            else:
                                trial_structure["closed_trials"]+=1
                                trial_structure["no_target" if count==0 else "one_target" if count==1 else "multiple_targets"]+=1
                                count=None
                    if count is not None:trial_structure["unclosed_start"]+=1
                if not source:subjects.add(sub);sessions.add((sub,ses))
        if paths[0].endswith("_channels.tsv"):
            types=Counter(r["type"] for r in table)
            schema.append({"run_count":len(paths),"types":dict(types),
                "emg_channels":[r["name"] for r in table if "EMG" in (r["name"]+" "+r["type"]+" "+r.get("description","")).upper()],
                "accelerometer_channels":[r["name"] for r in table if re.search("acceler|acc[xyz]",r["name"]+" "+r.get("description",""),re.I)]})
    # Normalization may renumber sessions/runs after omissions. Match within
    # subject by the complete target/onset sequence, not ordinal filename.
    def fingerprints(mapping):
        return Counter((k[0],tuple((label,round(onset,6)) for label,onset in v)) for k,v in mapping.items())
    f1,f2=fingerprints(runs),fingerprints(src)
    aligned=sum((f1&f2).values())
    return {"dataset":"Thapa2025 / NEMAR nm000324","doi":"10.82901/nemar.nm000324","paper_doi":"10.1038/s41597-025-06039-9",
        "tree":TREE,"verified_unique_blobs":len(entries),"participants":len(subjects),"sessions":len(sessions),
        "normalized_events_tables":len(runs),"source_events_tables":len(src),"channel_tables":len(channels),
        "matching_target_and_onset_runs":aligned,"matched_channel_run_keys":len(runs.keys()&channels.keys()),
        "normalized_events":dict(events),"source_events":dict(source_events),"target_count":sum(v for k,v in events.items() if TARGET.fullmatch(k)),
        "explicit_cancellation_labels":dict(positive),"source_trial_structure":dict(trial_structure),"channel_schemas":schema,
        "autonomous_cancellation_verified":False,"new_waveforms_loaded":False,
        "scope":"two metadata representations of same experiment; trial_end and self-paced targets are not cancellation"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(audit(a.root),indent=2)+"\n")
