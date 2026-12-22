"""Aggregate-only HTML report for the v2.8 fresh-subject benchmark."""
import argparse
from html import escape
import json
from pathlib import Path

def table(headers,rows):
    def cells(tag,values):return "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
    return "<div class='scroll'><table><thead><tr>"+cells("th",headers)+"</tr></thead><tbody>"+"".join("<tr>"+cells("td",r)+"</tr>" for r in rows)+"</tbody></table></div>"

def generate(metrics,output):
    d=json.loads(Path(metrics).read_text());data=d["fresh_data"];p=d["policy"];rows=[]
    for m,curve in d["old_fresh_physionet"].items():
        for z in curve:rows.append([m,z["threshold"],z["right_correct"],z["right_total"],f'{z["right_correct"]/z["right_total"]:.2%}',z["confusion"][0][3],z["confusion"][1][3],z["false_right"],f'{z["accepted"]/z["total"]:.2%}'])
    portable=[]
    for domain,r in d["portable"].items():
        for m,curve in r["curves"].items():
            for z in curve:
                c=z["by_true"];portable.append([domain,m,z["threshold"],z["correct_right"],z["true_right"],f'{z["correct_right"]/z["true_right"]:.2%}',c["0"]["right_outputs"],c["1"]["right_outputs"] if c["1"]["windows"] else "—",c["3"]["right_outputs"] if c["3"]["windows"] else "—",z["false_right"],z["unknown_right"]])
    q=p["frozen"]["selected"];checked=p["checked"]
    doc=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NeuroAI v2.8 fresh cohorts</title><style>
:root{{font-family:system-ui,sans-serif;background:#f4f6fa;color:#182234}}body{{margin:0}}main{{max-width:1100px;margin:auto;padding:28px}}h1{{margin-bottom:8px}}p{{line-height:1.6}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}}.card{{background:#fff;border:1px solid #d9dfe8;border-radius:10px;padding:16px}}.card b{{display:block;font-size:1.7rem;color:#214f79}}.card small{{color:#526073}}h2{{margin-top:34px}}.scroll{{overflow-x:auto;border:1px solid #d9dfe8;border-radius:8px;background:#fff}}table{{border-collapse:collapse;width:100%;font-size:.85rem;white-space:nowrap}}th,td{{padding:9px;border-bottom:1px solid #e2e7ee;text-align:right}}th{{background:#eef2f8}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}.warn{{background:#fff4dc;border-left:4px solid #ad741b;padding:12px}}code{{overflow-wrap:anywhere}}
</style></head><body><main><h1>NeuroAI v2.8 | Fresh motor imagery cohorts</h1><p>Frozen v2.7 standalone hand heads and three-channel log-covariance alignment. Offline analysis, not the full virtual-command stack or hardware validation.</p>
<div class="cards"><div class="card"><b>{data['physionet_people']}</b><small>new PhysioNet people</small></div><div class="card"><b>{data['alexmi_people']}</b><small>new AlexMI people</small></div><div class="card"><b>{data['recordings']}</b><small>new real recordings</small></div><div class="card"><b>{data['bytes']/1e6:.1f} MB</b><small>source data</small></div></div>
<h2>Frozen v2.7 standalone heads, new PhysioNet people</h2><p>Historical six-person control reproduced exactly before new test scoring. All 13 additional people are disjoint from earlier training, audit, test and resting EEG cohorts. All three imagery runs scored.</p>
{table(["Training","Threshold","Correct right","True right","Right recall","Rest→right","Left→right","False right","Coverage"],rows)}
<h2>Portable three-electrode model, new people and device</h2><p>First 60 seconds of each person's first recording used only for unlabeled alignment and excluded from scoring. Identical scored windows for raw and aligned models. AlexMI contains right-hand, both-feet and rest labels, not left-hand labels. Unknown transition outputs reported separately.</p>
{table(["Domain","Variant","Threshold","Correct right","True right","Recall","Rest→right","Left→right","Feet→right","False right","Unknown→right"],portable)}
<h2>Frozen risk policy</h2><p>Development-selected threshold: {escape(str(q))}. Empirical audit pass: {checked['empirical']}. Statistical pass: {checked['statistical']}. The fallback is the unaligned portable research comparator, not a certified safe device policy.</p>
<p class="warn">No aligned policy was selected on development data; no fresh-test thresholds were selected or optimized. At fixed .70 alignment recovers extra right windows on both cohorts, but false right outputs and unknown-transition outputs increase. Risk-neutral gain not demonstrated. v2.7 standalone heads cannot be directly used on AlexMI's three-channel intersection; the portable models are new research comparators, not the full v2.7/v2.6 command gates.</p>
<p>Previous control commit <code>{escape(d['control_commit'])}</code>. Local run {d['wall_seconds']:.1f} s. Full aggregate numbers and data hashes in metrics.json and fresh_manifest.json. Data citations: Schalk (2009), PhysioNet EEGMMIDB; Barachant (2026), NEMAR nm000138 v1.0.2, source EEG no redistribution.</p></main></body></html>"""
    Path(output).write_text(doc,encoding="utf-8")

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--metrics",default="reports/v2.8.0/metrics.json");ap.add_argument("--output",default="reports/v2.8.0/report.html");a=ap.parse_args();generate(a.metrics,a.output)
if __name__=="__main__":main()
