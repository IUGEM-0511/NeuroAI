"""Private aggregate report of fixed and personalized rhythm experiments."""
import argparse,html,json
from pathlib import Path

def auc(x):return "N/A" if x["median"] is None else f"{x['median']:.3f} (n={x['people']})"
def commands(c):
    a=c["left"]["left"]+c["right"]["right"];return f"{a} / {sum(v['left']+v['right'] for v in c.values())-a}"
def render(d):
    def h(x):return html.escape(str(x))
    p=["<!doctype html><html lang='en'><meta charset='utf-8'><title>NeuroAI v3.8.0</title>",
        "<style>body{font:16px system-ui;max-width:1260px;margin:30px auto;padding:0 20px;color:#182b38}table{border-collapse:collapse;width:100%;margin:10px 0 24px}th,td{padding:7px;text-align:right;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}h2{margin-top:34px}</style>",
        "<h1>NeuroAI v3.8.0 — Individual rhythm transfer</h1><p>Offline research only. AUCs are participant medians; N/A when a class is absent. Wang has no comparable rest labels. Cho relative-only research is not physical validation.</p>",
        f"<p>Frozen selection: {h(d['lock']['selection'])}</p>",
        f"<p>Source dimension stability: {h(d['source_stability'])}</p><p>Paired peak agreement: {h(d['paired_profile_consistency'])}</p>",
        f"<p>Cho strict physical: {h(d['cho_strict_physical'])}</p>"]
    for name,g in d["groups"].items():
        p.append(f"<h2>{h(name)}</h2><p>{g['records']} records; {g['segments']} later segments; {g['quality_rejected']} quality rejects. Profiles: {h(g['profiles'])}</p>")
        p.append("<table><tr><th>Variant</th><th>Motion</th><th>Hand</th><th>Target/other</th><th>Target/foot</th><th>Target/tongue</th><th>Error verifier</th><th>Direct correct/wrong</th><th>Guarded correct/wrong</th></tr>")
        for k,v in g["modes"].items():
            p.append(f"<tr><td>{h(k)}</td>"+"".join(f"<td>{auc(v['auc'][a])}</td>" for a in ("motion","hand","target_other","target_foot","target_tongue","verifier"))+
                     f"<td>{commands(v['direct'])}</td><td>{commands(v['guarded'])}</td></tr>")
        p.append("</table><table><tr><th>Variant</th><th>High-conf correct</th><th>High-conf wrong</th><th>Correct vetoed</th><th>Wrong vetoed</th><th>Guarded tongue commands</th></tr>")
        for k,v in g["modes"].items():
            a=v["high_confidence"];c=v["guarded"]["tongue"]
            p.append(f"<tr><td>{h(k)}</td>"+"".join(f"<td>{a[x]}</td>" for x in ("correct","wrong","veto_correct","veto_wrong"))+f"<td>{c['left']+c['right']}/{c['total']}</td></tr>")
        p.append("</table>")
    return "\n".join(p+["</html>"])
def main():
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v3.8.0"));a=p.parse_args()
    d=json.loads((a.report/"metrics.json").read_text());(a.report/"report.html").write_text(render(d),encoding="utf-8")
if __name__=="__main__":main()
