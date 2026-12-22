"""Standalone aggregate-only v2.7 HTML report; no external scripts."""
import argparse
from html import escape
import json
from pathlib import Path
import numpy as np

NAMES={"stable":"v2.6 Stable","transfer_candidate":"Transfer candidate","transfer_empirical":"Transfer empirical","transfer_stat":"Transfer statistical"}
CONDS={"0":"Original real EEG","10":"White 10 µV","mixed":"Mixed noise","eog":"EOG contamination"}
EXTERNAL={"bnci_only":"BNCI only","physionet_only":"PhysioNet only","combined":"Combined domains"}

def pct(x,n):
    return f"{100*x/n:.2f}%" if n else "—"

def table(headers,rows):
    cells=lambda tag,v:"".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in v)
    return "<div class='scroll'><table><thead><tr>"+cells("th",headers)+"</tr></thead><tbody>"+"".join("<tr>"+cells("td",r)+"</tr>" for r in rows)+"</tbody></table></div>"

def summarize(d):
    rows=[]
    for k,r in d["noise"].items():
        for m,z in r["methods"].items():
            e=z["direction"];cm=np.asarray(e["confusion"]);c=e["by_class"]["2"];n=c["n"]
            strict=(z["changes"][2]>0 and z["changes"][3]==0 and np.max(z["extra_wrong_pair"])<=0 and np.max(z["extra_wrong_pair_trials"])<=0)
            rows.append([CONDS[k],NAMES[m],e["correct"],int(cm[0,2:].sum()),e["wrong"],c["correct"],pct(c["correct"],n),z["emitted_false_by_class"][1],z["changes"][2],z["changes"][3],"yes" if strict else "—"])
    return rows

def generate(metrics,output):
    d=json.loads(Path(metrics).read_text());prov=d["additional_dataset"]
    policies=d["policies"];passes=sum(p["empirical"] for p in policies);stats=sum(p["stat"] for p in policies)
    conditions=[]
    for k,r in d["noise"].items():
        b=r["methods"]["stable"]["direction"]["by_class"]["2"]["correct"]
        vals=[(NAMES[m],z["direction"]["by_class"]["2"]["correct"],z["emitted_false_by_class"][1]) for m,z in r["methods"].items()]
        maximum=max(1,max(v[1] for v in vals))
        bars="".join(f"<div class='barrow'><span>{escape(name)}</span><div class='track'><div class='bar' style='width:{100*n/maximum:.2f}%'></div></div><b>{n}</b><small>{err} false right</small></div>" for name,n,err in vals)
        conditions.append("<section><h3>"+escape(CONDS[k])+"</h3>"+bars+"</section>")
    bounds=[]
    for q,r in d["source_audit"].items():
        for c,z in r["by_true"].items():
            bounds.append([q,{"0":"Rest","1":"Left"}[c],z["people"],z["people_with_false_right"],f'{100*z["upper"]:.2f}%',"yes" if r["passed"] else "no"])
    rest=[[k,NAMES[m],r["model_windows"],z["active"],z["by_class"][1],z["recordings_with_active"]] for k,r in d["external_rest_test"].items() for m,z in r["methods"].items()]
    external=[]
    for m,curve in d["external_held_imagery"].items():
        for z in curve:
            cm=z["confusion"];external.append([EXTERNAL[m],z["threshold"],z["right_correct"],z["right_total"],pct(z["right_correct"],z["right_total"]),cm[0][3],cm[1][3],z["false_right"],pct(z["accepted"],z["total"])])
    doc=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NeuroAI v2.7.0 — Transfer and risk report</title>
<style>
:root{{font-family:system-ui,sans-serif;color:#182234;background:#f4f6fa}}body{{margin:0}}main{{max-width:1140px;margin:auto;padding:28px}}h1{{font-size:2rem;margin-bottom:8px}}h2{{margin-top:38px}}p{{line-height:1.6}}.lead{{color:#48546a}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}}.card,section{{background:white;border:1px solid #d9dfe8;border-radius:10px;padding:18px}}.card b{{display:block;font-size:1.65rem;color:#214f79}}.card small{{color:#526073}}.scroll{{overflow-x:auto;border:1px solid #d9dfe8;border-radius:8px;background:white}}table{{border-collapse:collapse;width:100%;font-size:.86rem;white-space:nowrap}}th,td{{padding:10px;text-align:right;border-bottom:1px solid #e2e7ee}}th{{background:#eef2f8}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:12px}}.barrow{{display:grid;grid-template-columns:145px 1fr 35px 85px;gap:6px;align-items:center;font-size:.8rem;margin:8px 0}}.track{{background:#f0f3f7;height:12px;border-radius:4px}}.bar{{height:100%;background:#25728d;border-radius:4px}}.callout{{border-left:4px solid #ae7220;padding:12px 16px;background:#fff5e3}}code{{overflow-wrap:anywhere}}@media(max-width:600px){{main{{padding:14px}}.grid{{grid-template-columns:1fr}}.barrow{{grid-template-columns:105px 1fr 30px 75px}}}}
</style></head><body><main>
<h1>NeuroAI v2.7.0 | Cross-dataset hand transfer</h1><p class="lead">Matched BNCI 2a held-session replay and independent PhysioNet hand-imagery participants. Offline analysis only; not a medical or device-control validation.</p>
<div class="cards"><div class="card"><b>{prov['recordings']}</b><small>new real imagery EDFs</small></div><div class="card"><b>{len(prov['train_people'])} / {len(prov['audit_people'])} / {len(prov['test_people'])}</b><small>source train / audit / test people</small></div><div class="card"><b>{passes} / 9</b><small>empirical policy approvals</small></div><div class="card"><b>{stats} / 9</b><small>statistical screen approvals</small></div></div>
<h2>Matched BNCI: correct right and false right</h2><p>Bar length represents correct right windows, relative within each condition. False-right counts include rest and wrong true classes.</p><div class="grid">{''.join(conditions)}</div>
<h2>Exact task results</h2>{table(["Condition","Method","Correct all","False idle","Wrong direction","Correct right","Right recall","False right","New correct","New wrong","Strict net gain"],summarize(d))}
<p>Correct and wrong windows are evaluated on the same labeled quality-valid timeline as the frozen reference. Noise conditions reuse trials and cannot be pooled as independent observations. Unknown transitions are not assessed as correct or negative.</p>
<h2>Held source subject risk screen</h2><p>One adverse-event indicator per person and true negative class across their three recordings; no independent-window assumption. One-sided Clopper–Pearson, family alpha .05 / 12, fixed source budget 10%. Insufficient support fails closed. This is not a target-domain or zero-risk certificate.</p>
{table(["Source cutoff","True negative","People","Any false right","Upper bound","Screen"],bounds)}
<h2>Independent external test, no personalization</h2><p>Source held test subjects S031–036; fixed thresholds. Rest and left false right are separate. Coverage = emitted hand windows / labeled windows; the predicted state can be left, right or reject, not rest.</p>
{table(["Training","Fixed cutoff","Correct right","Right windows","Right recall","Rest→right","Left→right","False right","Coverage"],external)}
<h2>Held-out real rest</h2>{table(["Eyes","Method","Model-window passes","False active","False right","Recordings with active"],rest)}
<h2>Interpretation</h2><p class="callout">The statistical screen estimates source-domain subject-level risk only under exchangeability, with multiple-comparison correction. Even no observed false positives cannot establish zero underlying risk. BNCI test conditions reuse existing sessions, and the new data cover unilateral hand imagery/relaxation, not feet/tongue or unconstrained intentions. Experimental results must not replace a validated physical device decision system.</p>
<p>Control commit <code>{escape(d['control_commit'])}</code>. Source data provenance in <code>imagery_manifest.json</code>. CPU benchmark {d['timings']['wall_seconds']:.1f} seconds.</p>
</main></body></html>"""
    Path(output).write_text(doc,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--metrics",default="reports/v2.7.0/metrics.json");p.add_argument("--output",default="reports/v2.7.0/report.html");a=p.parse_args();generate(a.metrics,a.output)
if __name__=="__main__":main()
