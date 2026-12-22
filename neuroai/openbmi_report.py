"""Generate an aggregate, standalone OpenBMI report; no raw EEG or weights."""
import argparse
import html
import json
from pathlib import Path

def table(rows):
    return "<table><thead><tr>"+"".join(f"<th>{html.escape(str(v))}</th>" for v in rows[0])+"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in r)+"</tr>" for r in rows[1:])+"</tbody></table>"

def result_rows(methods):
    rows=[["Method","Correct right","Right recall","Left → right","Fixation → right","Correct left","Abstentions"]]
    for name,d in methods.items():
        a=d["right"];l=d["left"];f=d["fixation_proxy"]
        rows.append([name,f"{a['right']}/{a['total']}",f"{100*a['right']/max(1,a['total']):.1f}%",l["right"],f["right"],f"{l['left']}/{l['total']}",sum(v["rejected"] for v in d.values())])
    return rows

def render(m):
    sections=[]
    for key,title in (("development","Development — threshold selection"),("independent_audit","Independent audit — policy gate"),("test","Held-out day-two test — no tuning")):
        sections.append(f"<h2>{title}</h2>"+table(result_rows(m[key]["methods"])))
    a=m["audit"];f=m["frozen"];proto=m["protocol"]
    bounds=a["bounds"] or {}
    rows=[["True negative class","Audit people","People with new error","One-sided upper limit"]]
    for k,v in bounds.items():rows.append(["Fixation proxy" if k=="0" else "Left hand",v["people"],v["people_new"],f"{100*v['upper']:.2f}%"])
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>NeuroAI v2.9 OpenBMI</title>
<style>body{font:16px system-ui;background:#f5f7fa;color:#172433;max-width:1120px;padding:24px;margin:auto}h1{font-size:2rem}h2{margin-top:32px}table{border-collapse:collapse;width:100%;background:white;font-size:14px;margin:12px 0;display:block;overflow:auto}th,td{padding:12px;border-bottom:1px solid #dce3ee;text-align:left;white-space:nowrap}th{background:#e7eff7}aside{background:#fff3d7;padding:16px;border-left:4px solid #c68728}p{line-height:1.6}</style>
<h1>NeuroAI v2.9.0 · OpenBMI cross-date evaluation</h1>"""+f"<p>{m['data']['bdf']} real EEG recordings, 12 people, {m['data']['bytes']/1e9:.2f} GB. Distinct donor, development, audit and test people. First-day learning, unlabeled 60-second second-day covariance reference; quality failures remain in denominator.</p>"+f"<aside><strong>Policy: {'approved (research screen only)' if a['statistical'] else 'fallback to day-1 frozen baseline'}</strong><p>Frozen candidate {html.escape(str(f['params']))}; empirical audit {a['empirical']}; statistical audit {a['statistical']}. No physical command or clinical validation.</p></aside>"+''.join(sections)+"<h2>Independent person-level uncertainty</h2>"+table(rows)+"<p>Two negative classes, one-sided alpha 0.025 each, 10% screening budget. The fixation proxy is protocol-inferred; it is not labeled unrestricted rest. Correlated segments are not independent people. All alternatives except the approved fallback are exploratory.</p><h2>Source</h2><p>Lee et al. (2019), OpenBMI, <a href='https://doi.org/10.1093/gigascience/giz002'>original study</a>; <a href='https://data.nemar.org/nm000338/v1.0.5/'>NEMAR pinned BIDS v1.0.5</a>. Single offline-training run per day; no EEG redistribution.</p></html>"

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=Path("reports/v2.9.0"));a=p.parse_args()
    m=json.loads((a.report/"metrics.json").read_text());(a.report/"report.html").write_text(render(m),encoding="utf-8")

if __name__=="__main__":main()
