"""Aggregate HTML report for the four fixed source-exclusive folds."""
import argparse,json,html
from pathlib import Path

def auc(x):
    return f"{x['median']:.3f} ({x['people']})" if x['median'] is not None else "N/A"
def commands(c):
    a=c["left"]["left"]+c["right"]["right"]
    b=sum(v["left"]+v["right"] for v in c.values())-a
    return f"{a} / {b}"
def render(d):
    p=["<!doctype html><html lang='en'><meta charset='utf-8'><title>NeuroAI v3.7.0</title>",
       "<style>body{font:16px system-ui;max-width:1280px;margin:30px auto;padding:0 20px;color:#182a37}table{border-collapse:collapse;width:100%;margin:10px 0 26px}th,td{padding:7px;text-align:right;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}h2{margin-top:35px}</style>",
       "<h1>NeuroAI v3.7.0 · source-exclusive physiological transfer</h1><p>Retrospective, cue-defined EEG replay. No clinical/deployment validation. AUCs are participant medians, with valid subject counts in parentheses. All metrics exclude early adaptation trials; quality rejects remain in command denominators.</p>"]
    for name,f in d["folds"].items():
        p.append(f"<h2>{html.escape(name)}</h2><p>{f['people']} subjects, {f['segments']} later segments, {f['quality_rejected']} quality rejected, {f['adapted_people']} completed extra alignment; {f['adaptation_segments']} early usable segments. Subtype heads: {f['lock']['available_subtypes']}.</p>")
        if "strict_physical" in f:p.append("<p>Cho relative-only research. Strict physical acceptance: "+html.escape(str(f["strict_physical"]))+"</p>")
        p.append("<table><tr><th>Variant</th><th>Motion</th><th>Direction</th><th>Target vs other</th><th>Subtype max OOD</th><th>Error verifier</th><th>Direct correct/wrong</th><th>Guarded correct/wrong</th><th>Eligible recovery</th></tr>")
        for k,v in f["modes"].items():
            a=v["auc"];p.append(f"<tr><td>{html.escape(k)}</td>"+"".join(f"<td>{auc(a[x])}</td>" for x in ("motion","hand","target_other","multi_unknown","verifier_error"))+f"<td>{commands(v['direct'])}</td><td>{commands(v['guarded'])}</td><td>{f['lock']['selection'][k]['eligible']} / {v['recovery']['passed']}</td></tr>")
        p.append("</table><table><tr><th>Variant</th><th>High-confidence correct</th><th>High-confidence wrong</th><th>Correct vetoed</th><th>Wrong vetoed</th><th>Foot false commands</th><th>Both hands false</th><th>Left+right foot false</th><th>Right+left foot false</th></tr>")
        for k,v in f["modes"].items():
            h=v["high_confidence"];c=v["guarded"]
            p.append(f"<tr><td>{html.escape(k)}</td>"+"".join(f"<td>{h[x]}</td>" for x in ("correct","wrong","veto_correct","veto_wrong"))+
                     "".join(f"<td>{c[x]['left']+c[x]['right']}/{c[x]['total']}</td>" for x in ("foot","both_hands","left_hand_right_foot","right_hand_left_foot"))+"</tr>")
        p.append("</table>")
    return "\n".join(p+["</html>"])
def main():
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v3.7.0"));a=p.parse_args()
    d=json.loads((a.report/"metrics.json").read_text());(a.report/"report.html").write_text(render(d),encoding="utf-8")
if __name__=="__main__":main()
