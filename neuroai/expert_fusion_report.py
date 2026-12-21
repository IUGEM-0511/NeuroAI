"""Offline v2.0 aggregate report (no individual profiles or recordings)."""
import argparse,json
from pathlib import Path
from html import escape
from .robust_activity_report import NAMES as HISTORY, table, pct
NAMES={**HISTORY,"geometry":"v2.0 Riemannian geometry","fbcsp":"v2.0 filter-bank CSP","tcn":"v2.0 causal TCN",
       "equal_fusion":"v2.0 equal fusion","fixed_fusion":"v2.0 learned fixed fusion",
       "quality_fusion":"v2.0 quality-aware fusion","quality_dynamic":"v2.0 quality fusion + dynamic gate"}
NEW=list(NAMES)[-7:]
CONDITIONS={"0":"Original","10":"White 10 µV","mixed":"Mixed simulated artifacts","eog":"Recorded EOG waveform injection"}
EXPERTS=("geometry","fbcsp","tcn")
FUSIONS=("equal_fusion","fixed_fusion","quality_fusion")
def weights(v):return "/".join(pct(x,1) for x in v)
def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="2.0.0" or set(d["noise"])!=set(CONDITIONS):raise ValueError("Incomplete v2.0 metrics.")
    noise=d["noise"];rest=d["external_rest_test"]
    if any(set(noise[k]["methods"])!=(set(NEW) if k=="eog" else (set(NAMES) if k!="mixed" else set(list(HISTORY)[-4:]+NEW))) for k in CONDITIONS):
        raise ValueError("Missing method.")
    stage=[];force=[];joint=[];rr=[];quality=[];fusion=[];policy=[]
    for k,label in CONDITIONS.items():
        x=noise[k]
        for m,t in x["stages"].items():
            stage.append([label,NAMES[m],f"{t['activity_auc_pooled']:.3f}",pct(t["activity_mean_subject_ba"]),pct(t["motor_mean_subject_ba"])])
        q=x["quality"];quality.append([label,x["quality_valid"],f"{q['mean_severity']:.3f}",weights(q["mean_activity_weights"]),weights(q["mean_motor_weights"])])
    for m,name in NAMES.items():
        force.append([name,*[pct(noise[k]["methods"][m]["forced"]["mean_subject_balanced_accuracy"]) if m in noise[k]["methods"] else "—" for k in CONDITIONS]])
        for k,label in CONDITIONS.items():
            if m not in noise[k]["methods"]:continue
            z=noise[k]["methods"][m]["joint"]
            joint.append([name,label,*[pct(z[f]) for f in ("coverage_all","accepted_accuracy","correct_fraction_all","idle_active_fraction_quality_valid","correct_active_fraction_quality_valid")]])
        row=[name]
        for e in ("eyes_open","eyes_closed"):
            z=rest[e]["methods"][m];row.extend([f"{pct(z['active_fraction_all'],4)} ({z['active']})",z.get("active_bouts","—")])
        rr.append(row)
    for m,z in d["mixtures"].items():
        fusion.append([NAMES[m],*[weights(v) for v in z["mean_activity_endpoints"]],*[weights(v) for v in z["mean_motor_endpoints"]],z["quality_supported_folds"]])
    for m,z in d["policies"].items():
        policy.append([NAMES[m],z["enabled_folds"],str(z["slope_counts"]),str(z["dwell_counts"]),pct(z["max_calibration_idle"]),pct(z["max_calibration_rest"],4),"/".join(pct(x) for x in z["mean_calibration_correct_active"])])
    html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v2.0 multi-expert quality-aware research</title><style>
body{{font:16px system-ui,sans-serif;line-height:1.5;color:#172c3e;background:#f5f8fa;margin:0;padding:2rem}}main{{max-width:1380px;margin:auto}}h1{{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.1}}table{{border-collapse:collapse;background:white;width:100%;text-align:left}}td,th{{border-bottom:1px solid #dae3eb;padding:.6rem}}thead{{background:#e0edf1;font-size:.85rem}}.scroll{{overflow:auto}}.facts{{display:flex;flex-wrap:wrap;gap:1rem}}.facts div{{flex:1;min-width:10rem;background:white;border:1px solid #cddde5;padding:1rem;border-radius:.5rem}}.facts strong{{display:block;font-size:1.6rem}}small{{color:#526879}}</style><body><main>
<small>NEUROAI / v2.0.0 / RESEARCH CLASSIFICATION</small><h1>Multi-expert decoding &amp; signal quality-aware fusion</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-person folds</div><div><strong>{noise['0']['original_windows']:,}</strong>Original labeled E windows per condition</div><div><strong>{d['rest_split']['test_recordings']}</strong>Held-out real rest recordings</div><div><strong>{d['timings']['benchmark_wall_seconds']:.1f}s</strong>Full CPU benchmark</div></div>
{table("Independent activity and motor stages",["Condition","Method","Pooled activity AUC","Binary BA","Four-class motor BA"],stage)}
<p>BA = mean-participant balanced accuracy. Activity is a cue-defined task proxy. Motor BA scores active reference samples only.</p>
{table("Five-state forced classification",["Method",*CONDITIONS.values()],force)}
{table("Classification with abstention",["Method","Condition","Coverage","Accepted accuracy","Correct / original","Idle as active¹","Correct active¹"],joint)}
<p>¹ Denominator is corresponding quality-valid reference windows; coverage and correct / original use all original windows. Quality fusion and quality+dynamic share forced scores. No E-dependent selection; historical controls not freshly fit.</p>
{table("Quality-conditioned mean expert weights on independent test",["Condition","Valid windows","Mean severity","Activity geometry/CSP/TCN","Motor geometry/CSP/TCN"],quality)}
{table("Calibration mixture endpoints, mean across folds",["Method","Activity low","Activity high","Motor low","Motor high","Quality supported folds"],fusion)}
<p>All weights shown in order geometry/FBCSP/TCN; endpoints are aggregate means, not individual models. Severity represents relative distribution shift, not an artifact type.</p>
{table("External real rest — active fraction of all model-window passes",["Method","Open active (count)","Open bouts","Closed active (count)","Closed bouts"],rr)}
<p>Same held-out recordings replayed across nine models; no verified moment-to-moment intent. Bouts are contiguous active same-class window outputs, not command events.</p>
{table("Frozen OOF policy calibration",["Method","Enabled folds","Slope counts","Dwell counts","Max idle","Max rest","Mean correct active (0/10/mixed)"],policy)}
<p>Calibration budgets (worst supported groups): idle {pct(d['budgets']['idle'])}, rest {pct(d['budgets']['rest'])}. Calibration budgets do not guarantee evaluation risk.</p>
<h2>Experimental limitations</h2><p>Historical commit <code>{escape(d['control']['source_commit'])}</code> not refit. EOG injection uses measured eye-motion waveform from separate baseline but artificial coupling; no measured EMG stress library and no naturally occurring artifact ground truth. No prospective cohort, clinical validation, hardware, command output or device latency. Existing virtual-command pipeline unchanged. See <a href="README.md">protocol</a> and <a href="metrics.json">aggregate metrics</a>.</p></main></body></html>"""
    Path(output_path).write_text(html,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v2.0.0");a=p.parse_args();r=Path(a.directory);generate(r/"metrics.json",r/"report.html")
if __name__=="__main__":main()
