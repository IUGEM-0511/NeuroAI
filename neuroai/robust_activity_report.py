"""Offline aggregate v1.9 report (no individual profiles or EEG)."""
import argparse,json
from pathlib import Path
from html import escape

NAMES={"v16_combined":"v1.6 combined (historical)","v17_personal_fixed":"v1.7 fixed (historical)",
       "v17_personal_adaptive":"v1.7 adaptive (historical)","dual_single":"v1.8 dual single (historical)",
       "dual_matched_dwell":"v1.8 matched dwell (historical)","dual_calibrated_dwell":"v1.8 calibrated dwell (historical)",
       "legacy_static":"v1.9 matched legacy + static","robust_linear_static":"v1.9 robust features + static",
       "robust_consistent_static":"v1.9 consistency + static","robust_dynamic":"v1.9 consistency + dynamic"}
STAGES={"legacy":"Matched legacy","robust_linear":"Robust features","robust_consistent":"Robust + consistency"}
CONDITIONS={"0":"Original","10":"White 10 µV","mixed":"Mixed simulated artifacts"}
def pct(v,n=2):return "—" if v is None else f"{100*v:.{n}f}%"
def table(title,cols,rows):
    return f"<h2>{escape(title)}</h2><div class='scroll'><table><thead><tr>"+''.join(f"<th>{escape(str(c))}</th>" for c in cols)+"</tr></thead><tbody>"+''.join("<tr>"+''.join(f"<td>{escape(str(v))}</td>" for v in r)+"</tr>" for r in rows)+"</tbody></table></div>"
def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.9.0" or set(d["noise"])!=set(CONDITIONS):raise ValueError("Incomplete v1.9 metrics.")
    noise=d["noise"];rest=d["external_rest_test"];pol=d["policies"]
    if any(set(noise[k]["methods"])!=(set(NAMES) if k!="mixed" else set(list(NAMES)[-4:])) for k in CONDITIONS):raise ValueError("Missing method.")
    stages=[]
    for k,label in CONDITIONS.items():
        a=noise[k]
        for sk,name in STAGES.items():
            t=a["activity"][sk];stages.append([label,name,f"{t['activity_auc_pooled']:.3f}",f"{t['mean_subject_auc']:.3f}",pct(t["activity_mean_subject_ba"]),pct(t["idle_positive"]),pct(t["active_positive"]),pct(a["motor_mean_subject_ba"])])
    forced=[];joint=[]
    for m,name in NAMES.items():
        forced.append([name]+[pct(noise[k]["methods"][m]["forced"]["mean_subject_balanced_accuracy"]) if m in noise[k]["methods"] else "—" for k in CONDITIONS])
        for k,label in CONDITIONS.items():
            if m not in noise[k]["methods"]:continue
            t=noise[k]["methods"][m]["joint"]
            joint.append([name,label,*[pct(t[f]) for f in ("coverage_all","accepted_accuracy","correct_fraction_all","idle_active_fraction_quality_valid","correct_active_fraction_quality_valid")]])
    rr=[]
    for m,name in NAMES.items():
        row=[name]
        for e in ("eyes_open","eyes_closed"):
            t=rest[e]["methods"][m];row.extend([f"{pct(t['active_fraction_all'],4)} ({t['active']})",t.get("active_bouts","—")])
        rr.append(row)
    pp=[[NAMES[k],v["enabled_folds"],str(v["slope_counts"]),str(v["dwell_counts"]),pct(v["max_calibration_idle"]),pct(v["max_calibration_rest"],4),"/".join(pct(x) for x in v["mean_calibration_correct_active"])] for k,v in pol.items()]
    h=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v1.9 noise-robust activity research</title><style>
body{{font:16px system-ui,sans-serif;line-height:1.5;color:#172c3e;background:#f5f8fa;margin:0;padding:2rem}}main{{max-width:1300px;margin:auto}}h1{{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.1}}table{{border-collapse:collapse;background:white;width:100%;text-align:left}}td,th{{border-bottom:1px solid #dae3eb;padding:.6rem}}thead{{background:#e0edf1;font-size:.85rem}}.scroll{{overflow:auto}}.facts{{display:flex;flex-wrap:wrap;gap:1rem}}.facts div{{flex:1;min-width:10rem;background:white;border:1px solid #cddde5;padding:1rem;border-radius:.5rem}}.facts strong{{display:block;font-size:1.6rem}}small{{color:#526879}}</style><body><main>
<small>NEUROAI / v1.9.0 / RESEARCH CLASSIFICATION</small><h1>Noise-robust activity detection &amp; dynamic thresholds</h1><p>{escape(d["protocol"])}</p>
<div class="facts"><div><strong>{d["participants"]}</strong>Held-person folds</div><div><strong>{noise["0"]["original_windows"]:,}</strong>Original labeled E windows per condition</div><div><strong>{d["rest_split"]["test_recordings"]}</strong>Held-out real rest recordings</div><div><strong>{d["timings"]["benchmark_wall_seconds"]:.1f}s</strong>Full CPU benchmark</div></div>
{table("Independent activity stage",["Condition","Head","Pooled AUC","Mean-person AUC","Binary BA","Idle positive @ .5","Active positive @ .5","Shared motor BA"],stages)}
<p>BA is mean-participant balanced accuracy. Activity is a task-cue proxy, not measured intention. All new methods use same motor scores. Mixed artifacts are synthetic.</p>
{table("Forced five-state balanced accuracy",["Method",*CONDITIONS.values()],forced)}
{table("Classification with abstention",["Method","Condition","Coverage","Accepted accuracy","Correct / original","Idle as active¹","Correct active¹"],joint)}
<p>¹ Denominator is corresponding quality-valid labeled windows; coverage/correct-original use all original windows. Dynamic and consistency-static share forced scores. No E selection or guarantees from calibration. No historical mixed condition.</p>
{table("External rest — active fraction of all model-window passes",["Method","Open active (count)","Open bouts","Closed active (count)","Closed bouts"],rr)}
<p>Same rest cohort replayed over nine models; not verified intention. Bouts are contiguous accepted positive same-class windows, not commands.</p>
{table("Frozen OOF calibration and policy selection",["Method","Enabled folds","Slope counts","Dwell counts","Max idle","Max rest","Mean correct active (0/10/mixed)"],pp)}
<p>Worst supported calibration group limits: idle {pct(d["budgets"]["idle"])}, rest {pct(d["budgets"]["rest"])}. Dynamic slope is nonnegative; a slope of zero is a valid outcome.</p>
<h2>Experimental boundaries</h2><p>Historical control commit <code>{escape(d["control"]["source_commit"])}</code> not refit. Matched legacy is freshly fitted on the same new augmentations for a fairer ablation. No independent prospective cohort, measured artifact library, device latency, or actual commands. No clinical validation. Prior virtual-command pipeline unchanged. See <a href="README.md">protocol</a> and <a href="metrics.json">aggregate JSON</a>.</p></main></body></html>"""
    Path(output_path).write_text(h,encoding="utf-8")

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--directory",default="reports/v1.9.0")
    a=q.parse_args();p=Path(a.directory);generate(p/"metrics.json",p/"report.html")
if __name__=="__main__":main()
