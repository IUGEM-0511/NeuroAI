"""Render private aggregate-only split risk report."""
import argparse,json,html
from pathlib import Path
from .split_risk_benchmark import REPORT
from .openbmi_spatial_report import table,rate
def render(m):
    out=["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>",
         "<title>NeuroAI v3.5 independent risk calibration</title><style>body{max-width:1100px;margin:auto;padding:24px;font:16px system-ui;color:#14252f;background:#f7f9fb}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #d8e1e8;text-align:left}th{background:#e6edf4}aside{background:#fff4dc;padding:14px;border-left:4px solid #b98117}h2{margin-top:28px}.scroll{overflow:auto}pre{white-space:pre-wrap}</style>",
         "<h1>NeuroAI v3.5.0 — Lightweight split decoding</h1>",
         "<aside>Offline cue-defined experiment; no new live policy approved. Weibo is a preprocessed derivative. Observed or relative quality masks do not establish hardware safety. Out-of-scope motor tasks are tabulated separately.</aside>",
         "<p>Temporal motion and mean spatial direction heads; independent earlier logit calibration, class-specific empirical recovery floors, no target label adaptation.</p>",
         "<h2>Development lock</h2><pre>"+html.escape(json.dumps(m["lock"],indent=2))+"</pre>"]
    for k,g in m["groups"].items():
        rows=[["Method","Correct L","Correct R","Rest→L","Rest→R","L→R","R→L","Wrong"]]
        for n,v in g["methods"].items():
            l=v["left"];r=v["right"];f=v["fixation_proxy"]
            rows.append([n,rate(l["left"],l["total"]),rate(r["right"],r["total"]),f["left"],f["right"],l["right"],r["left"],f["left"]+f["right"]+l["right"]+r["left"]])
        out.extend(["<h2>"+html.escape(k)+"</h2>",f"<p>{g['people']} dataset participants; {g['segments']} in-scope / {g['all_segments']} total segments; {g['rejected']} in-scope quality rejects; {g['supported']} calibrated profiles.</p>",table(rows)])
        def val(v):return "n/a" if v["median"] is None else f"{v['median']:.3f} ({v['people']} people)"
        out.append(table([["Stage score","Motion AUC","Hand AUC","Motion Brier","Hand Brier"]]+[[n,val(v["motion"]),val(v["direction"]),val(g["brier"][n]["motion"]),val(g["brier"][n]["direction"])] for n,v in g["auc"].items()]))
        if g["out_of_scope"]:
            names={"3":"feet","4":"both hands","5":"left hand + right foot","6":"right hand + left foot"}
            out.append(table([["Out-of-scope task","Total","Quality rejected","Baseline output","Raw split output","Frozen split output"]]+[[names[n],v["total"],v["rejected_quality"],v["non_target_command"]["baseline"],v["non_target_command"]["split_raw_direct"],v["non_target_command"]["split_frozen"]] for n,v in g["out_of_scope"].items()]))
        out.append("<details><summary>New wrong command audit</summary><pre>"+html.escape(json.dumps(g["error_audit"],indent=2))+"</pre></details>")
    out.append("<h2>Risk screen</h2><pre>"+html.escape(json.dumps(m["screen"],indent=2))+"</pre></html>")
    return "".join(out)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=REPORT);a=p.parse_args()
    source=a.report/"metrics.json"
    if not source.exists():source=a.report/"openbmi_metrics.json"
    (a.report/"report.html").write_text(render(json.loads(source.read_text())),encoding="utf-8")
if __name__=="__main__":main()
