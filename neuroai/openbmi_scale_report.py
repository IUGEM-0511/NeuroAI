"""Build a standalone aggregate-only v3.0 OpenBMI report."""
import argparse
import html
import json
from pathlib import Path
from .openbmi_scale_data import REPORT

def esc(x):return html.escape(str(x))
def table(rows):
    return "<div class='scroll'><table><thead><tr>"+"".join(f"<th>{esc(x)}</th>" for x in rows[0])+"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{esc(x)}</td>" for x in row)+"</tr>" for row in rows[1:])+"</tbody></table></div>"

def rate(a,b):return f"{100*a/b:.1f}%" if b else "n/a"
def val(v):return "n/a" if v is None else f"{v:.3f}"

def result_rows(methods):
    rows=[["Method","Correct right","Recall","Left → right","Fixation → right","Correct left","Abstentions"]]
    for name,d in methods.items():
        r=d["right"];l=d["left"];f=d["fixation_proxy"]
        rows.append([name,f"{r['right']}/{r['total']}",rate(r["right"],r["total"]),l["right"],f["right"],f"{l['left']}/{l['total']}",sum(x["rejected"] for x in d.values())])
    return rows

def failure_rows(f):
    total=f["total"];missing=total-f["categories"]["correct_right"]
    return [["Decision outcome","Count","Share of right trials","Share of misses"]]+[[k,v,rate(v,total),rate(v,missing) if k!="correct_right" else "—"] for k,v in f["categories"].items()]

def render(m):
    d=m["data"];audit=m["audit"];gate=m["final_test_gate"];fresh=m["fresh_diagnostics"];frozen=m["frozen"]
    out=["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>NeuroAI v3.0 OpenBMI</title>",
         """<style>body{font:16px system-ui;background:#f5f7fa;color:#172433;max-width:1180px;margin:auto;padding:28px}h1{font-size:2rem}h2{margin-top:32px}p{line-height:1.6}.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}.metric{background:white;border:1px solid #dbe4ef;padding:18px;border-radius:12px}.metric b{font-size:1.6rem;display:block}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px;margin:12px 0}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #dce3ee;white-space:nowrap}th{background:#e7eff7}aside{background:#fff3d7;padding:16px;border-left:4px solid #c68728}small{color:#44596d}</style>""",
         "<h1>NeuroAI v3.0.0 · Cross-date individual drift study</h1>",
         f"<p>OpenBMI / NEMAR v1.0.5, offline cue-defined segments, original BDF data. {'Full fixed cohort' if d['complete'] else 'Incomplete fixed cohort; missing recordings not replaced'}.</p>",
         "<div class='summary'>"+''.join(f"<div class='metric'><small>{esc(k)}</small><b>{esc(v)}</b></div>" for k,v in [("Original recordings",f"{d['recordings']}/{d['expected_recordings']}"),("Fresh complete people",len(d["new_complete_people"])),("Raw data verified",f"{d['bytes']/1e9:.2f} GB"),("v2.9 replay","Exact" if m["v29_replay_exact"] else "Mismatch")])+"</div>",
         f"<aside><strong>Release: {'screened candidate' if gate['release'] else 'unchanged frozen baseline'}</strong><p>Development candidate: {esc(frozen['policy'])}; audit reason: {esc(audit['reason'])}; test final veto passed: {gate['empirical']}. No clinical or physical command validation.</p></aside>"]
    for key,title in (("development","Development (previously evaluated people; now development only)"),("independent_audit","Independent audit — fixed policy"),("test","Final unseen test — fixed one-time veto")):
        if m[key]:
            out.extend([f"<h2>{title}</h2><p>{m[key]['people']} people</p>",table(result_rows(m[key]["methods"]))])
    rows=[["True negative class","Audit people","New-error people","Upper bound"]]
    for k,v in (audit["bounds"] or {}).items():rows.append(["Fixation proxy" if k=="0" else "Left",v["people"],v["people_new"],rate(v["upper"],1)])
    out.extend(["<h2>Risk gate</h2>",table(rows),"<p>One-sided exact subject-level bounds, 0.025 for each of two negative classes, 10% budget for probability of any new false-right segment in an independent person. Missing audit people or no candidate fails closed. Not a claim that baseline is safe.</p>"])
    if fresh:
        out.append("<h2>Why the frozen baseline misses right-hand trials</h2>")
        # Combine fresh audit and test decision categories; no individual window data.
        combined={"total":0,"categories":{},"quality_flags":{}}
        for split in ("independent_audit","test"):
            if m[split]:
                f=m[split]["failure"];combined["total"]+=f["total"]
                for key in ("categories","quality_flags"):
                    for k,v in f[key].items():combined[key][k]=combined[key].get(k,0)+v
        out.extend([table(failure_rows(combined)),table([["Quality flag (may overlap)","Right trials"]]+list(combined["quality_flags"].items())),
                    "<p>These categories locate the rejection or misclassification stage. They do not establish fatigue, attention, environment or neurological causation.</p>",
                    "<h2>Person-level drift and performance</h2>",
                    table([["Correlation (descriptive Spearman)","People","ρ"]]+[[k,v["n"],val(v["rho"])] for k,v in fresh["correlations"].items()]),
                    table([["Alignment","Improved","Worsened","Unchanged"]]+[[name,*[fresh[k][v] for v in ("improved","worsened","unchanged")]] for name,k in [("Full","full_alignment_people"),("Half","half_alignment_people")]]),
                    table([["Comparison","Mean change (pp)","95% subject bootstrap interval (pp)","People"]]+[[k,f"{100*fresh[k]['mean']:.2f}",f"[{100*fresh[k]['lower']:.2f}, {100*fresh[k]['upper']:.2f}]",fresh[k]["people"]] for k in ("day1_to_day2_recall_delta","full_alignment_recall_delta","half_alignment_recall_delta") if fresh[k] is not None]),
                    "<p>Drift is log-Euclidean distance between earlier unlabeled references, normalized by channel count. Laterality AUC is a post-hoc C3/C4 mu/beta power-ratio diagnostic, never a policy input. Correlations are exploratory, not causal.</p>",
                    "<h2>Fixed threshold sensitivity (diagnostic only)</h2>",
                    table([["Cutoff","Correct right","False right from left","False right from fixation"]]+[[v["threshold"],v["counts"]["right"]["right"],v["counts"]["left"]["right"],v["counts"]["fixation_proxy"]["right"]] for v in fresh["fixed_baseline_threshold_curve"]]),
                    table([["Valid-segment margin AUC","People","Median"]]+[[k,v["people"],val(v["median"])] for k,v in fresh["score_margin_auc"].items()]),
                    "<p>These fixed curves use held labels only for reporting. They cannot alter the frozen policy.</p>"])
        for k,v in fresh["strata"].items():out.extend([f"<h3>Drift stratum: {esc(k)} ({v['people']} people)</h3>",table(result_rows(v["methods"]))])
    out.extend(["<h2>Attribution and limitations</h2><p>Lee et al. (2019) OpenBMI, <a href='https://doi.org/10.1093/gigascience/giz002'>original study</a>; <a href='https://data.nemar.org/nm000338/v1.0.5/'>pinned NEMAR BIDS derivative</a>. One offline-training run per day. Fixation is a protocol-inferred proxy, not demonstrated unconstrained rest. No raw EEG, predictions by trial or weights in this report. See the versioned manifest and protocol.</p></html>"])
    return "".join(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=REPORT);a=p.parse_args()
    m=json.loads((a.report/"metrics.json").read_text());(a.report/"report.html").write_text(render(m),encoding="utf-8")

if __name__=="__main__":main()
