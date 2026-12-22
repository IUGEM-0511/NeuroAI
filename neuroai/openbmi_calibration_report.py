"""Aggregate-only v3.2 report; no individual EEG data."""
import argparse
import html
import json
from pathlib import Path
from .openbmi_calibration_benchmark import REPORT
from .openbmi_spatial_report import table,rate

def render(m):
    d=m["data"]
    out=["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>NeuroAI v3.2 calibrated fusion</title>",
         """<style>body{font:16px system-ui;background:#f6f8fa;color:#15263b;max-width:1150px;margin:auto;padding:24px}h1{font-size:2rem}h2{margin-top:30px}p{line-height:1.6}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;background:white;margin:12px 0}td,th{padding:10px 12px;text-align:left;border-bottom:1px solid #dbe3ef;white-space:nowrap}th{background:#e9eff6}aside{padding:16px;border-left:4px solid #9a671e;background:#fff3dc}</style>""",
         "<h1>NeuroAI v3.2.0 · Personalized threshold calibration &amp; spatial evidence fusion</h1>",
         f"<p>{d['reused_recordings']} reused original BDFs and {d['new_recordings']} previously unscored online-feedback BDFs ({d['new_bytes']/1e9:.2f} GB). {d['new_segments']} novel protocol segments; {d['quality_rejected']} raw guard rejections.</p>",
         "<aside><strong>Research only; selected policy remains baseline.</strong> Fresh recordings are of previously evaluated people. No independent fresh-subject claim or physical command validation. All policy choices frozen before evaluating new-run labels.</aside>",
         "<p>Primary heads fit on day-one trial identities 0–59. Stage-specific reliability weights and a separate verifier use 60–79; thresholds and local negative-screen floors use 80–99. Separate left/right thresholds; no accepted command may be flipped, vetoed or overwritten by the recovery guard.</p>"]
    groups=m["groups"]
    for k,title in (("development","Development"),("retrospective_combined","Retrospective offline replay"),
                    ("prior_online_combined","Previously evaluated online runs"),("new_online_audit","New online audit"),
                    ("new_online_test","New online final test"),("new_online_combined","New online combined descriptive")):
        s=groups[k];rows=[["Method","Correct left","Correct right","Fix→left","Fix→right","Left→right","Right→left","Total wrong","Accepted precision"]]
        for name,v in s["methods"].items():
            l=v["left"];r=v["right"];f=v["fixation_proxy"];wrong=f["left"]+f["right"]+l["right"]+r["left"];correct=l["left"]+r["right"]
            rows.append([name,rate(l["left"],l["total"]),rate(r["right"],r["total"]),f["left"],f["right"],l["right"],r["left"],wrong,rate(correct,correct+wrong)])
        out.extend([f"<h2>{title} ({s['people']} people)</h2>",f"<p>{s['calibrated_people']} profiles supported. Correct recall denominator includes quality rejects.</p>",table(rows)])
        dg=s["diagnostics"]
        out.append(table([["Matched valid-score AUC","Equal fusion","Personal weights"]]+[[name,format(dg[name]["equal_three_path"]["median"],".3f") if dg[name]["equal_three_path"]["median"] is not None else "n/a",format(dg[name]["weighted"]["median"],".3f") if dg[name]["weighted"]["median"] is not None else "n/a"] for name in ("movement_auc","hand_auc")]))
        if k=="new_online_combined":
            out.append(table([["Prespecified verifier floor","Correct","Wrong","Accepted"]]+[[x["verifier_floor"],x["correct"],x["wrong"],x["accepted"]] for x in s["risk_coverage_curve"]]))
            out.extend(["<h3>Why genuine rejected hand cues were not recovered</h3>",table([["Exclusive bottleneck","Count"]]+[(key,v) for key,v in dg["failure_breakdown"].items()]),f"<p>Diagnostic policy: {dg['failure_policy']}</p>"])
    for key,title in (("retrospective_screen","Retrospective screen"),("prior_online_screen","Previously evaluated online screen"),("new_online_screen","New audit"),("new_online_final_screen","Final veto")):
        s=m[key];out.extend([f"<h2>{title}</h2>",f"<p>Empirical: {s['empirical']}; promoted: {s['promoted']}; {html.escape(s['reason'])}.</p>"])
        if s["comparison"]:
            out.append(table([["True→predicted","Added","Removed","People with new predictions"]]+[[k,v["added"],v["removed"],v["people_new"]] for k,v in s["comparison"].items()]))
    out.append("<h2>Dataset &amp; limitations</h2><p>OpenBMI Lee et al. (2019), <a href='https://doi.org/10.1093/gigascience/giz002'>article</a>; pinned <a href='https://data.nemar.org/nm000338/v1.0.5/'>NEMAR BIDS dataset</a>. All labels are protocol cue labels; fixation is an idle proxy. AUC uses usable signal windows, versus accepted command precision/recall over the task protocol. Score fusion uses shared EEG channels, not independent sensors. No subject-level results or feature caches published. Not a medical or device safety validation.</p></html>")
    return "".join(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=REPORT);a=p.parse_args()
    (a.report/"report.html").write_text(render(json.loads((a.report/"metrics.json").read_text())),encoding="utf-8")
if __name__=="__main__":main()
