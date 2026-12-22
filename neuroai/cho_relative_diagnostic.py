"""Exploratory Cho2017 ranking after the physical quality gate rejects all data.

The relative gate is dimensionless and is not a replacement for the physical
quality guard. No target labels are used for adaptation or selection.
"""
import argparse
import html
import json
from pathlib import Path
from . import cho_temporal_data as cho
from . import openbmi_scale_data as offline
from . import openbmi_spatial_benchmark as v31
from . import personal_calibration as pc
from . import temporal_hard_benchmark as bench

def run(cache,external,report):
    lock=json.loads((report/"frozen_policy.json").read_text())
    strict=json.loads((report/"metrics.json").read_text())
    g=strict["groups"]["cho_combined"]
    if g["quality_rejected"]!=g["segments"] or lock!=strict["lock"]:
        raise ValueError("This post-failure diagnostic requires the original strict all-reject result")
    digest=offline.digest_rows(offline.NEW_MANIFEST)
    def get(p,d):return offline.load_cache(cache,p,d,digest)[0]
    donors=[get(p,1) for p in offline.DONOR]
    source=v31.Source(donors)
    learner=bench.Learner(donors,source.old.heads)
    source_dev=[]
    for p in offline.DEV:
        z=get(p,2);source_dev.append(learner.evaluate(z,z["ref"],profile=z["ref_ok"]))
    if pc.select(source_dev)!=lock["source_only"]:
        raise ValueError("Source-only policy changed")
    rows=cho.manifest(external)
    def evaluate(ids):
        out=[]
        for p in ids:
            z=cho.load(external,p,rows,relative=True)
            out.append(learner.evaluate(z,z["ref"],profile=z["ref_ok"]))
        return out
    a=evaluate(cho.AUDIT);t=evaluate(cho.TEST)
    groups={k:bench.summary(v,lock["source_only"]) for k,v in dict(cho_audit=a,cho_final=t,cho_combined=a+t).items()}
    for k,g in groups.items():
        if g["segments"]!=strict["groups"][k]["segments"]:
            raise ValueError("Changed protocol denominator")
    result=dict(version="3.3.0",analysis="post-failure exploratory relative-scale diagnostic",
        relative_gate="prefix median maximum channel peak-to-peak; numeric limits 3 and .001 times reference scale",
        physical_quality_pass=False,original_strict_quality_rejected=strict["groups"]["cho_combined"]["quality_rejected"],
        frozen_source=lock["source_only"],groups=groups,release=False)
    (report/"relative_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    rows_html=[]
    for k,g in groups.items():
        rows_html.append("<h2>"+html.escape(k)+"</h2><p>Participants: "+str(g["people"])+"; segments: "+str(g["segments"])+"; relative rejected: "+str(g["quality_rejected"])+"</p><pre>"+html.escape(json.dumps(dict(movement_auc=g["movement_auc"],hand_auc=g["hand_auc"],hard_diagnostics=g["hard_diagnostics"]),indent=2))+"</pre>")
    (report/"relative_report.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Exploratory relative-scale diagnostic</title><style>body{font:16px system-ui;max-width:900px;margin:40px auto;padding:0 16px}pre{background:#f4f4f4;padding:12px;overflow:auto}</style><h1>Exploratory relative-scale diagnostic</h1><p>The physical quality guard rejected the complete strict cohort. This follow-up is not confirmatory, does not establish physical signal quality, does not change the frozen policy, and is not an operational command safety evaluation. All target labels were reserved for evaluation. Cue-free gaps are idle proxies.</p>'+''.join(rows_html)+'</html>')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=offline.CACHE)
    p.add_argument("--external",type=Path,default=cho.RELATIVE_CACHE)
    p.add_argument("--report",type=Path,default=bench.REPORT)
    a=p.parse_args();run(a.cache,a.external,a.report)
if __name__=="__main__":main()
