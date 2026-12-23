"""Private source-frozen and exploratory cross-day budget report."""
import argparse,json,html
from pathlib import Path
def fmt(v):return "N/A" if v is None else f"{v:.3f}"
def commands(c):
    a=c["left"]["left"]+c["right"]["right"];return f"{a} / {sum(v['left']+v['right'] for v in c.values())-a}"
def render(d,extra=None):
    def h(v):return html.escape(str(v))
    p=["<!doctype html><html lang='en'><meta charset='utf-8'><title>NeuroAI v3.9.0</title>",
       "<style>body{font:16px system-ui;max-width:1380px;margin:30px auto;padding:0 20px;color:#182b38}table{border-collapse:collapse;width:100%;margin:12px 0 24px}th,td{padding:7px;text-align:right;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}h2{margin-top:30px}</style>",
       "<h1>NeuroAI v3.9.0 · cross-date few-shot calibration</h1><p>Offline cue-defined research. Label budgets refer to annotated trials; OpenBMI has matched no-cue proxies. Wang lacks true rest. No deployment approval.</p>",
       f"<p>Frozen main policy: {h(d['lock']['selection'])}</p>"]
    for item in (d,extra):
        if item is None:continue
        exploratory=item is extra
        for label,g in item["groups"].items():
            p.append(f"<h2>{h(label)} {'— post-hoc exploratory' if exploratory else '— frozen main'}</h2><p>{g['people']} people, {g['segments']} second-day segments, {g['quality_rejected']} quality rejected. Retrospective minimum budget: {h(g['minimum'])}</p>")
            p.append("<table><tr><th>Method / budget</th><th>Motion AUC</th><th>Hand AUC</th><th>Hand balanced acc.</th><th>Target/other</th><th>Target/tongue</th><th>Direct C/W</th><th>Guarded C/W</th><th>Recovery C/W</th><th>Risk screen</th><th>Hand AUC paired delta</th></tr>")
            for name,v in g["methods"].items():
                if exploratory and not name.startswith("validated_spatial"):continue
                a=v["auc"];diff=v.get("paired_hand",{});ci=f"{fmt(diff.get('median'))} [{fmt(diff.get('lower'))}, {fmt(diff.get('upper'))}]"
                p.append(f"<tr><td>{h(name)}</td>"+"".join(f"<td>{fmt(a[k]['median'])}</td>" for k in ("motion","hand"))+
                         f"<td>{fmt(v['balanced_accuracy']['median'])}</td><td>{fmt(a['target_other']['median'])}</td><td>{fmt(a['target_tongue']['median'])}</td>"+
                         "".join(f"<td>{commands(v[k])}</td>" for k in ("direct","guarded","recovery"))+
                         f"<td>{v['screen']['passed']}</td><td>{ci}</td></tr>")
            p.append("</table><table><tr><th>Method</th><th>Labeled trials</th><th>Valid annotated motor trials</th><th>Motion updates</th><th>Hand updates</th><th>Target updates</th></tr>")
            for k,v in g["methods"].items():
                if exploratory and not k.startswith("validated_spatial"):continue
                c=v["calibration"];p.append(f"<tr><td>{h(k)}</td><td>{c['labeled_trials']}</td><td>{c['quality_valid_annotated_trials']}</td>"+"".join(f"<td>{c['enabled'][s]}</td>" for s in ("motion","hand","target"))+"</tr>")
            p.append("</table>")
    return "\n".join(p+["</html>"])
def main():
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v3.9.0"));a=p.parse_args()
    d=json.loads((a.report/"metrics.json").read_text());f=a.report/"exploratory"/"metrics.json";e=json.loads(f.read_text()) if f.exists() else None
    (a.report/"report.html").write_text(render(d,e),encoding="utf-8")
if __name__=="__main__":main()
