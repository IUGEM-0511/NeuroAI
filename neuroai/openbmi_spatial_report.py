"""Standalone aggregate report for the spatial conflict benchmark."""
import argparse
import html
import json
from pathlib import Path
from .openbmi_spatial_benchmark import REPORT

def table(rows):
    return "<div class='scroll'><table><thead><tr>"+"".join(f"<th>{html.escape(str(x))}</th>" for x in rows[0])+"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{html.escape(str(x))}</td>" for x in row)+"</tr>" for row in rows[1:])+"</tbody></table></div>"

def rate(v,n):return f"{100*v/n:.2f}%" if n else "n/a"

def render(m):
    d=m["data"];out=["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>NeuroAI v3.1 spatial conflict</title>",
    """<style>body{font:16px system-ui;background:#f5f7fa;color:#14233a;max-width:1180px;margin:auto;padding:24px}h1{font-size:2rem}h2{margin-top:30px}p{line-height:1.6}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;background:white;margin:12px 0}td,th{padding:10px 12px;text-align:left;border-bottom:1px solid #dbe3ef;white-space:nowrap}th{background:#e9eff6}aside{padding:16px;border-left:4px solid #c17c19;background:#fff3dc}</style>""",
    "<h1>NeuroAI v3.1.0 · Individual spatial separation / bilateral conflict</h1>",
    f"<p>{d['reused_original_recordings']} replayed offline BDFs; {d['new_original_recordings']} previously unscored online-feedback BDFs ({d['new_bytes']/1e9:.2f} GB). New recordings of previously evaluated subjects, not new people. All quality rejects remain in the denominator.</p>",
    "<aside><strong>No new command policy promoted.</strong> Original v3.0 frozen baseline remains unchanged. The new online records are held runs of known participants, and the audit sample is insufficient for the four-error-pair research bound.</aside>"]
    for k,title in [("development","Development"),("retrospective_combined","Retrospective day-two offline replay (42 people)"),("online_audit","New online-run audit (12 people)"),("online_test","New online-run final test (6 people)"),("online_combined","New online-run combined descriptive comparison (18 people)")]:
        s=m[k];rows=[["Method","Correct left","Correct right","Left → right","Right → left","Fixation → left","Fixation → right"]]
        for name,v in s["methods"].items():
            l=v["left"];r=v["right"];f=v["fixation_proxy"]
            rows.append([name,rate(l["left"],l["total"]),rate(r["right"],r["total"]),l["right"],r["left"],f["left"],f["right"]])
        out.extend([f"<h2>{title}</h2>",table(rows)])
        if k in ("retrospective_combined","online_combined","online_test"):
            rows=[["Hand discrimination, valid imagery only","People","Median AUC","Median balanced accuracy"]]
            for name,v in s["hand_discrimination"].items():
                rows.append([name,v["auc"]["people"],f"{v['auc']['median']:.3f}" if v["auc"]["median"] is not None else "n/a",f"{v['balanced_accuracy']['median']:.3f}" if v["balanced_accuracy"]["median"] is not None else "n/a"])
            out.extend([table(rows),"<p>AUC uses named left/right cue labels, conditional on passing the raw guard; accepted-command recall uses all segments. Neither is a clinical claim.</p>"])
    for k,title in [("retrospective_screen","Retrospective screen"),("online_screen","Online audit"),("online_final_test_screen","Online final test")]:
        s=m[k];out.append(f"<h2>{title}</h2><p>Empirical: {s['empirical']}; statistical promotion: {s['statistical']}; reason: {html.escape(s['reason'])}.</p>")
        if s["comparison"]:
            rows=[["True → predicted","Added","Removed","People with new output"]]+[[k,v["added"],v["removed"],v["people_new"]] for k,v in s["comparison"].items()]
            out.append(table(rows))
    out.append("<h2>Source and interpretation</h2><p>OpenBMI Lee et al. (2019), <a href='https://doi.org/10.1093/gigascience/giz002'>study</a>, pinned <a href='https://data.nemar.org/nm000338/v1.0.5/'>NEMAR BIDS data</a>. Fixed nine channels and four covariance bands; spatial filters are covariance-space CSP, not full raw-signal FBCSP. Day-one chronological fit/mining split. Fixation is a protocol proxy, not verified absence of motor intention. The online-feedback task is a distinct condition, not a live command or hardware test by NeuroAI. No raw signals, individual predictions or model weights published.</p></html>")
    return "".join(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=REPORT);a=p.parse_args()
    (a.report/"report.html").write_text(render(json.loads((a.report/"metrics.json").read_text())),encoding="utf-8")
if __name__=="__main__":main()
