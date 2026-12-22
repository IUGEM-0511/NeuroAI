"""Private aggregate-only report for stage-isolated experiments."""
import argparse,json,html
from pathlib import Path
from .decoupled_benchmark import REPORT
from .openbmi_spatial_report import table,rate

def render(m):
    out=["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>",
         "<title>NeuroAI v3.4 isolated motion and direction</title><style>body{max-width:1100px;margin:auto;padding:24px;font:16px system-ui;color:#14252f;background:#f7f9fb}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #d8e1e8;text-align:left}th{background:#e6edf4}aside{background:#fff4dc;padding:14px;border-left:4px solid #b98117}h2{margin-top:28px}.scroll{overflow:auto}</style>",
         "<h1>NeuroAI v3.4.0 — Stage isolation and device quality</h1>",
         "<aside>No new live policy approved. Reused cohorts, no new subjects. Relative Cho results are simulated research outputs, not physical safety passes. Cue-free gaps are an idle proxy.</aside>",
         "<p>Motion uses reflection-invariant time features. Hand uses mean spatial features; independent stage voting and chronological verifier/threshold calibration. Physical quality veto is unchanged.</p>",
         "<h2>Development lock</h2><pre>"+html.escape(json.dumps(m["lock"],indent=2))+"</pre>"]
    if "quality" in m:out.extend(["<h2>Cross-device quality calibration</h2>",table([["Metric","Value"]]+[[k,str(v)] for k,v in m["quality"].items()])])
    for key,g in m["groups"].items():
        rows=[["Method","Correct L","Correct R","Idle→L","Idle→R","L→R","R→L","Wrong"]]
        for k,v in g["methods"].items():
            l=v["left"];r=v["right"];f=v["fixation_proxy"]
            rows.append([k,rate(l["left"],l["total"]),rate(r["right"],r["total"]),f["left"],f["right"],l["right"],r["left"],f["left"]+f["right"]+l["right"]+r["left"]])
        out.extend(["<h2>"+html.escape(key)+"</h2>",f"<p>{g['people']} participants; {g['segments']} segments; {g['rejected']} rejected by evaluated mask; {g['supported']} paired profiles.</p>",table(rows)])
        def a(v):return "n/a" if v["median"] is None else f"{v['median']:.3f} ({v['people']} people)"
        out.append(table([["Ranking method","Movement AUC","Hand AUC"]]+[[k,a(v),a(g["hand_auc"][k])] for k,v in g["movement_auc"].items()]))
        if key in ("new_online_combined","cho_relative_calibrated_combined"):out.append(table([["Failure stage","Count"]]+list(g["rejection_pipeline"].items())))
    out.append("<h2>Risk screen</h2><pre>"+html.escape(json.dumps(m["screen"],indent=2))+"</pre></html>")
    return "".join(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=REPORT);a=p.parse_args()
    source=a.report/"metrics.json"
    if not source.exists():source=a.report/"openbmi_metrics.json"
    (a.report/"report.html").write_text(render(json.loads(source.read_text())),encoding="utf-8")
if __name__=="__main__":main()
