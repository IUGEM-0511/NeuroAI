"""Aggregate frozen v5.7 private reports without exposing subject-level data."""
import argparse,json
from pathlib import Path
import numpy as np
from .delayed_intent_benchmark import lock

def aggregate(report,prior=None):
    held={f.name.removesuffix("-held.json"):json.loads(f.read_text()) for f in report.glob("*-held.json")}
    hist={f.name.removesuffix("-history.json"):json.loads(f.read_text()) for f in report.glob("*-history.json")}
    groups={"a2":[k for k in held if k.startswith("bnci-")],
            "b2":[k for k in held if k.startswith("b2-") and k not in ("b2-1","b2-5")],
            "b2_partial":[k for k in held if k in ("b2-1","b2-5")],
            "eye":[k for k in held if k.startswith("eye-")]}
    result={}
    for group,names in groups.items():
        if not names:continue
        a=[held[n] for n in sorted(names)]
        v=dict(people=len(a),trials=sum(r["trials"] for r in a),windows=sum(r["windows"] for r in a))
        v["auc"]={k:{j:float(np.mean([r["auc"][k][j]["macro"] for r in a if r["auc"][k][j]["macro"] is not None])) if any(r["auc"][k][j]["macro"] is not None for r in a) else None for j in a[0]["auc"][k]} for k in a[0]["auc"]}
        v["difficult"]={}
        for k in ("high","low"):
            rows=[r["difficult"][k] for r in a]
            v["difficult"][k]=dict(trials=sum(r["trials"] for r in rows),windows=sum(r["windows"] for r in rows),
                side=[sum(r["side"][j] for r in rows) for j in (0,1)],
                correct={j:sum(r["correct"][j] for r in rows) for j in rows[0]["correct"]})
        ph=[r["physiology"] for r in a]
        v["physiology"]=dict(valid=sum(r["valid"] for r in ph),bound_fail=sum(r["bound_fail"] for r in ph),
            max_mu_delta=max(r["max_mu_delta"] for r in ph),max_beta_delta=max(r["max_beta_delta"] for r in ph),strata={})
        for k in ("ocular","mi_high","mi_low","rest"):
            vals=[r["strata"][k] for r in ph if k in r["strata"]]
            if vals:v["physiology"]["strata"][k]=dict(people=len(vals),n=sum(r["n"] for r in vals),
                **{j:float(np.median([r[j] for r in vals if r[j] is not None])) if any(r[j] is not None for r in vals) else None for j in vals[0] if j!="n"})
        v["selector"]=dict(global_weights=[hist[n]["selector"]["global_weight"] for n in sorted(names)],conditional_people=sum(len(set(hist[n]["selector"]["weights"].values()))>1 for n in names))
        if "counts" in a[0]:
            v["counts"]={k:{j:sum(r["counts"][k][j] for r in a) for j in a[0]["counts"][k]} for k in a[0]["counts"]}
            v["negative"]={k:{j:sum(r["negative"][k][j] for r in a) for j in a[0]["negative"][k]} for k in a[0]["negative"]}
            v["thresholds"]=sum(r["threshold"] is not None for r in a);v["absolute_pass"]=sum(r["absolute"] for r in a)
            if prior is not None:
                v["matched_v56"]=all(json.loads((prior/(n+"-held.json")).read_text())["counts"]["selected"]==held[n]["counts"]["v56"] for n in names)
        result[group]=v
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.7.0"));p.add_argument("--prior",type=Path);p.add_argument("--output",type=Path);a=p.parse_args();r=aggregate(a.report,a.prior)
    if a.output:lock(a.output,r)
    else:print(json.dumps(r,indent=2,allow_nan=False))
