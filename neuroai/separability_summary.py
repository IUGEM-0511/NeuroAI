"""Summarize private v6.4 reports without publishing participant scores."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from . import active_ocular_benchmark as v63, typed_ocular_benchmark as old
from .delayed_intent_benchmark import lock

def summarize(root):
    out={}
    for domain in ("bnci","eye"):
        rows=[json.loads(f.read_text()) for f in sorted(root.glob(f"{domain}-*-held.json"))]
        hist=[json.loads(f.read_text()) for f in sorted(root.glob(f"{domain}-*-freeze.json"))]
        if not rows:continue
        cases=[f for f in sorted(root.glob(f"{domain}-*-witness.npz"))]
        metrics={}
        for k in rows[0]["metrics"]:
            m=[r["metrics"][k] for r in rows]
            count=lambda field:sum(x[field] for x in m)
            trial=lambda field:np.sum([x["metrics"][field] for x in m],axis=0).tolist()
            windows=np.zeros((3,2),int)
            for f in cases:
                with np.load(f,allow_pickle=False) as z:
                    y=z["y"];q=z["valid"];c=old.commands(z[f"score_{k}"])
                    for i in (1,2):
                        windows[0,i-1]+=int((q&(y==i)).sum())
                        windows[1,i-1]+=int((q&(y==i)&(c==i)).sum())
                        windows[2,i-1]+=int((q&(y==i)&(c>0)&(c!=i)).sum())
            metrics[k]=dict(correct=trial("correct"),eligible=trial("eligible"),wrong=trial("wrong"),
                false=sum(sum(sum(a) for a in x["metrics"]["false_windows"].values()) for x in m),new_false=count("new_false_windows"),
                new_wrong_windows=count("new_wrong_windows"),new_wrong_trials=count("new_wrong_trials"),
                window_eligible=windows[0].tolist(),window_correct=windows[1].tolist(),window_wrong=windows[2].tolist())
        pair={k:{j:sum(r["pairs"][k][j] for r in rows) for j in rows[0]["pairs"][k]} for k in v63.ARMS}
        attr={}
        for k in v63.ARMS:
            attr[k]={}
            for kind in ("false","wrong_direction"):
                a=[r["attribution"][k][kind] for r in rows]
                d={i:sum(v[i] for v in a) for i in ("n","sum","absolute","relative")}
                for i in ("bands","electrodes"):d[i]={j:sum(v[i].get(j,0.) for v in a) for j in sorted(set().union(*(v[i] for v in a)))}
                attr[k][kind]=d
        stable={"motion":[0,0],"direction":[0,0]}
        for f in cases:
            stem=f.name.replace("-witness.npz","")
            h=json.loads((root/f"{stem}-freeze.json").read_text())["witness"]
            a=json.loads((root/f"{stem}-held.json").read_text())["witness"]["held_effect"]
            if a is None or h["effects"][0] is None:continue
            for j,k in enumerate(stable):
                for i in h["stable"].get(k,[]):
                    stable[k][0]+=1;stable[k][1]+=int(a[j][i]*h["effects"][0][j][i]>0)
        diagnostic={k:dict(status=dict(Counter(r["diagnostics"][k]["status"] for r in hist)),
                            reasons=dict(Counter(a for r in hist for a in r["diagnostics"][k]["reasons"]))) for k in hist[0]["diagnostics"]}
        out[domain]=dict(people=len(rows),valid=sum(r["valid"] for r in rows),route=dict(Counter(r["route"] for r in rows)),metrics=metrics,pairs=pair,attribution=attr,
                         witness_complete=sum(bool(r["witness"]["stable"].get("motion") and r["witness"]["stable"].get("direction")) for r in hist),
                         historical_effect_sign_on_held=stable,diagnostic=diagnostic,
                         negative_tasks={k:{j:sum(r["negatives"][k].get(j,{}).get("new",0) for r in rows) for j in sorted(set().union(*(r["negatives"][k] for r in rows)))} for k in metrics})
    ss=[json.loads(f.read_text()) for f in root.glob("*-ssvep-*.json")]
    if ss:
        unique={(r["source"]["person"],r["source"]["session"]):r["valid"] for r in ss}
        out["ssvep"]=dict(recordings=len(unique),unique_valid=sum(unique.values()),evaluations=sum(r["valid"] for r in ss),
            false={k:sum(sum(r["metrics"][k]["metrics"]["false_windows"]["ssvep"]) for r in ss) for k in ss[0]["metrics"]})
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.4.0"));a=p.parse_args()
    z=summarize(a.report);lock(a.report/"aggregate.json",z)
