"""Aggregate private frozen v5.8 reports without publishing study measurements."""
import argparse,json
from pathlib import Path
import numpy as np
from .delayed_intent_benchmark import lock

def med(v):
    q=[x for x in v if x is not None];return float(np.median(q)) if q else None
def mean(v):
    q=[x for x in v if x is not None];return float(np.mean(q)) if q else None
def summary(root):
    read=lambda pattern:[json.loads(p.read_text()) for p in sorted(root.glob(pattern))]
    result={}
    for ds in ("a2","eye"):
        a=read(f"{ds}-*-held.json");h=read(f"{ds}-*-history.json")
        if not a:continue
        r=dict(people=len(a),windows=sum(v["windows"] for v in a),valid=sum(v["valid"] for v in a),bound_fail=sum(v["bound_fail"] for v in a),nonraw=sum(v["routed"]!=["raw","raw"] for v in a),metrics={},witness={},strata={})
        r["maxima"]={k:max((v["maxima"][k] for v in a if v["maxima"][k] is not None),default=None) for k in a[0]["maxima"]}
        for k in a[0]["metrics"]:
            m=[v["metrics"][k] for v in a];w=[v["witness"][k] for v in a]
            r["metrics"][k]=dict(auc=mean(v["auc"] for v in m),**{s:[sum(v[s][j] for v in m) for j in (0,1)] for s in ("correct","wrong","eligible")},false_windows=sum(sum(sum(z) for z in v["false_windows"].values()) for v in m),false_by_group={g:[sum(v["false_windows"].get(g,[0,0])[j] for v in m) for j in (0,1)] for g in sorted(set().union(*(v["false_windows"] for v in m)))})
            r["witness"][k]=dict(**{s:sum(v[s] for v in w) for s in ("trials","complete_post","sign_preserved","raw_sign_n")},deviation=mean(v["deviation"] for v in w),template_error=mean(v["template_error"] for v in w),raw_template_error=mean(v["raw_template_error"] for v in w))
        for k in a[0]["strata"]:
            z=[v["strata"][k] for v in a]
            r["strata"][k]=dict(windows=sum(v["windows"] for v in z),**{s:{j:med(v[s][j] for v in z) for j in z[0][s]} for s in ("coupling_ant","coupling_motor","gain")})
            if "correct" in z[0]:r["strata"][k]["correct"]={j:sum(v["correct"][j] for v in z) for j in z[0]["correct"]}
        r["hist_calibration_usable"]=sum(v["fit_count"]>=8 and v["validation_count"]>=8 for v in h)
        result[ds]=r
    for group,ids in (("gaze_exploratory",(24,27)),("gaze_new",(13,33))):
        pp=[p for p in ids if (root/f"gaze-{p}-held.json").exists()]
        if not pp:continue
        a=[json.loads((root/f"gaze-{p}-held.json").read_text()) for p in pp]
        r=dict(people=len(a),aligned=sum(v["aligned"] for v in a),attempted=sum(v["held_source"]["attempted"] for v in a),correctable=sum(v["correctable"] for v in a),bound_fail=sum(v["bound_fail"] for v in a),max_hardware_ms=max(v["held_source"]["max_hardware_alignment_error_ms"] for v in a),groups={k:{s:sum(v["groups"][k][s] for v in a) for s in ("aligned","correctable")} for k in a[0]["groups"]})
        raw=[json.loads((root/f"gaze-{p}-raw-observation.json").read_text()) for p in pp if (root/f"gaze-{p}-raw-observation.json").exists()]
        if raw:
            r["raw_observation"]={k:dict(**{s:sum(v["groups"][k][s] for v in raw) for s in ("optically_aligned","valid_raw","trial_baseline_pairs")},coupling=[med(v["groups"][k]["coupling_ant_central"][j] if v["groups"][k]["coupling_ant_central"] else None for v in raw) for j in (0,1)]) for k in raw[0]["groups"]}
        result[group]=r
    a=read("injection-*.json");a=[v for v in a if "distinct_pairs" in v]
    if a:
        result["injection"]=dict(people=len(a),pairs=sum(v["distinct_pairs"] for v in a),valid=sum(v["valid"] for v in a),metric={k:{j:med(v["metric"][k][j] for v in a) for j in a[0]["metric"][k]} for k in a[0]["metric"]})
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.8.0"));p.add_argument("--output",type=Path);a=p.parse_args();s=summary(a.report)
    if a.output:lock(a.output,s)
    else:print(json.dumps(s,indent=2,allow_nan=False))
