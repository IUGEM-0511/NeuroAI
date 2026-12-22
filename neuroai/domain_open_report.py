"""Create a local aggregate-only research report from v3.6.0 metrics."""
import argparse
import html
import json
from pathlib import Path

def render(data):
    def esc(v):
        return html.escape(str(v))
    def pct(a,b):
        return f"{100*a/b:.2f}%" if b else "N/A"
    def auc(x):
        return f"{x['median']:.3f} (n={x['people']})" if x['median'] is not None else "N/A"
    page=["<!doctype html><html lang='en'><meta charset='utf-8'><title>NeuroAI v3.6.0</title>",
          "<style>body{font:16px system-ui;max-width:1180px;margin:30px auto;padding:0 20px;color:#192931}table{border-collapse:collapse;width:100%;margin:12px 0 25px}th,td{padding:8px;text-align:right;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}h2{margin-top:36px}small{color:#43535c}</style>",
          "<h1>NeuroAI v3.6.0 — domain and unknown-intent audit</h1>",
          "<p>Offline cue-defined research, not clinical or real-time validation. No-cue is a proxy; relative quality is not physical acceptance. No policy promotion follows from these tables.</p>",
          f"<p>Frozen selection: {esc(data['lock']['selection'])}.</p>"]
    for name,g in data["groups"].items():
        page.append(f"<h2>{esc(name)}</h2><p>{g['people']} records; {g['segments']} segments; {g['quality_rejected']} quality rejected.</p>")
        page.append("<table><tr><th>Feature model</th><th>Motion median AUC</th><th>Hand median AUC</th><th>Target vs other median AUC</th></tr>")
        for k,v in g["auc"].items():
            page.append(f"<tr><td>{esc(k)}</td>"+"".join(f"<td>{auc(v[m])}</td>" for m in ("motion","hand","target_vs_other"))+"</tr>")
        page.append("</table><table><tr><th>Policy</th><th>Left recall</th><th>Right recall</th><th>No-cue false command</th><th>Non-target false command</th><th>Wrong direction</th><th>Coverage</th></tr>")
        for name2,m in g["methods"].items():
            a,b,c,d=(m[k] for k in ("rest","left","right","other"))
            commands=sum(v["left"]+v["right"] for v in m.values())
            page.append(f"<tr><td>{esc(name2)}</td><td>{pct(b['left'],b['total'])}</td><td>{pct(c['right'],c['total'])}</td><td>{a['left']+a['right']}/{a['total']}</td><td>{d['left']+d['right']}/{d['total']}</td><td>{b['right']+c['left']}</td><td>{pct(commands,g['segments'])}</td></tr>")
        h=g["high_confidence"]
        page.append(f"</table><p>High-confidence proposals: {h['proposed_correct']} correct / {h['proposed_wrong']} wrong; combined veto rejected {h['vetoed_correct']} correct / {h['vetoed_wrong']} wrong.</p>")
    return "\n".join(page+["</html>"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=Path("reports/v3.6.0"))
    a=p.parse_args();data=json.loads((a.report/"metrics.json").read_text())
    (a.report/"report.html").write_text(render(data),encoding="utf-8")

if __name__=="__main__":main()
