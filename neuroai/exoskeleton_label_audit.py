"""Audit public BIDS metadata before considering autonomous-stop EEG training.

Input is a JSON list of {path, sha, content}, fetched from the public NEMAR
mirror on007788. Git blob hashes must match; no raw signal access is needed.
Never treat decoder outputs, device commands or feedback as human decisions.
"""
import argparse,csv,hashlib,io,json,re
from collections import Counter
from pathlib import Path

def audit(files):
    rows={x["path"]:x for x in files}
    if len(rows)!=len(files):raise ValueError("duplicate metadata path")
    for x in rows.values():
        b=x["content"].encode("utf-8")
        if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=x["sha"]:raise ValueError("Git blob mismatch")
    counts=Counter();channels=Counter();label_map={};subjects=set();sessions=set();event_tables=0;motion_tables=0
    for p,x in rows.items():
        if not p.endswith("_events.tsv"):continue
        side=json.loads(rows[p[:-3]+"json"]["content"])
        prefix=p.split("/");subjects.add(prefix[0]);sessions.add(tuple(prefix[:2]));event_tables+=1
        acq=re.search(r"_acq-([^_]+)_events.tsv",p).group(1)
        ty=side["trial_type"];levels=ty["Levels"];desc=ty["Description"]
        key=(acq,desc);label_map.setdefault(key,set()).update(levels.values())
        for r in csv.DictReader(io.StringIO(x["content"]),delimiter="\t"):
            if r["trial_type"] not in levels:raise ValueError("unmapped trial type")
            counts[(acq,levels[r["trial_type"]])]+=1
    for p,x in rows.items():
        if p.endswith("_eeg.json"):
            j=json.loads(x["content"]);channels[(j.get("EEGChannelCount"),j.get("EOGChannelCount"),j.get("EMGChannelCount",None),j.get("SamplingFrequency"))]+=1
        if "/motion/" in p and p.endswith("_channels.tsv"):motion_tables+=1
    return {"dataset":"NEMAR on007788 / OpenNeuro ds007788","doi":"10.82901/nemar.on007788","source":"https://github.com/nemarDatasets/on007788",
      "verified_blobs":len(rows),"subjects":len(subjects),"subject_sessions":len(sessions),"event_tables":event_tables,
      "motion_channel_tables":motion_tables,"event_rows":sum(counts.values()),
      "counts":[{"stream":a,"label":b,"rows":n} for (a,b),n in sorted(counts.items())],
      "definitions":[{"stream":a,"description":b,"levels":sorted(v)} for (a,b),v in sorted(label_map.items())],
      "eeg_metadata":[{"EEG":a,"EOG":b,"EMG":c,"sampling_Hz":d,"records":n} for (a,b,c,d),n in channels.items()],
      "admission":False,"reason":"Decoder-derived prediction, exoskeleton command and feedback are not independent autonomous cancellation labels. No verified simultaneous EMG or matched normal-end versus self-cancel ground truth in audited metadata.",
      "scope":"deterministic trial01 sample in sessions 02 and 09 of all seven subjects; metadata only, no raw EEG fit or device safety inference"}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("inputs",type=Path,nargs="+");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(audit([r for f in a.inputs for r in json.loads(f.read_text())]),indent=2)+"\n")
