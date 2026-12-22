"""Offline v2.3 aggregate report."""
import argparse,json
from pathlib import Path
from html import escape
from .expert_fusion_report import CONDITIONS
from .robust_activity_report import pct,table
from .tiered_risk_report import positive_precision,CHANNELS
NAMES={"matched_v22":"v2.2 matched","adaptive_only":"Adaptive allocation only","temporal_only":"Temporal evidence only",
       "adaptive_temporal":"Adaptive + temporal","adaptive_temporal_half":"Combined half-budget"}
RISKS=("idle","idle_trial","rest","wrong","wrong_trial")
def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="2.3.0" or d["participants"]!=9 or set(d["noise"])!=set(CONDITIONS) or set(d["policies"])!=set(NAMES):raise ValueError("Incomplete v2.3 metrics.")
    noise=d["noise"];rest=d["external_rest_test"]
    joint=[];trial=[];classrows=[];rr=[];pol=[];audit=[];comparison=[]
    for k,c in CONDITIONS.items():
        b=noise[k]["methods"]["matched_v22"];h=noise[k]["historical"]
        for m,name in NAMES.items():
            z=noise[k]["methods"][m];x=z["joint"];e=z["direction"];t=z["trial"];cm=e["confusion"]
            joint.append([c,name,sum(cm[0][2:]),e["wrong"],e["correct"],pct(x["idle_active_fraction_quality_valid"]),pct(e["wrong_active_fraction"]),pct(e["correct_active_fraction"]),pct(positive_precision(z)),pct(x["coverage_all"])])
            trial.append([c,name,pct(t["idle_trial_any_false"]),pct(t["active_trial_any_correct"]),pct(t["active_trial_any_wrong"]),pct(t["active_trial_clean_correct"]),pct(t["active_trial_no_positive"])])
            for cl,v in e["by_class"].items():classrows.append([c,name,CHANNELS[cl],v["n"],v["correct"],v["wrong"],v["miss_or_idle"],pct(v["recall"]),pct(v["wrong_fraction"])])
            if m!="matched_v22":
                same=(x["idle_active_fraction_quality_valid"]<=b["joint"]["idle_active_fraction_quality_valid"] and e["wrong_active_fraction"]<=b["direction"]["wrong_active_fraction"])
                same_trial=(t["idle_trial_any_false"]<=b["trial"]["idle_trial_any_false"] and t["active_trial_any_wrong"]<=b["trial"]["active_trial_any_wrong"])
                comparison.append([c,name,e["correct"]-b["direction"]["correct"],"yes" if same else "no","yes" if same_trial else "no",pct(e["correct_active_fraction"]-b["direction"]["correct_active_fraction"])])
        if b["direction"]["confusion"]!=h["direction"]["confusion"]:comparison.append([c,"Historical refit difference",b["direction"]["correct"]-h["direction"]["correct"],"—","—","—"])
    for m,name in NAMES.items():
        row=[name]
        for e in ("eyes_open","eyes_closed"):
            z=rest[e]["methods"][m];row.extend([f"{pct(z['active_fraction_all'],4)} ({z['active']})",z["recordings_with_active"],"/".join(map(str,z["by_class"]))])
        rr.append(row)
        for c,z in d["policies"][m]["by_class"].items():
            alloc=", ".join(f"{int(u)/16*100:g}% × {n}" for u,n in sorted(z["allocations"].items(),key=lambda x:int(x[0])))
            hist=", ".join(f"{h} × {n}" for h,n in sorted(z["history_counts"].items()))
            pol.append([name,CHANNELS[c],alloc,hist,z["primary_pass"],z["any_pass"],*[z["selected_counts"].get(t,0) for t in ("primary","guarded","conservative","off")]])
            audit.append([name,CHANNELS[c],*[pct(z["max_selection_budget_fraction"][k],2) for k in RISKS],*[pct(z["max_selected_audit_budget_fraction"][k],2) for k in RISKS]])
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v2.3 adaptive evidence</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;color:#172c3e;background:#f5f8fa;margin:0;padding:2rem}}main{{max-width:1380px;margin:auto}}h1{{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.1}}table{{border-collapse:collapse;background:white;width:100%;text-align:left}}td,th{{border-bottom:1px solid #dae3eb;padding:.55rem}}thead{{background:#e0edf1;font-size:.85rem}}.scroll{{overflow:auto}}.facts{{display:flex;flex-wrap:wrap;gap:1rem}}.facts div{{flex:1;min-width:10rem;background:white;border:1px solid #cddde5;padding:1rem;border-radius:.5rem}}.facts strong{{display:block;font-size:1.6rem}}small{{color:#526879}}.note{{border-left:4px solid #ad761a;padding:0.7rem 1rem;background:#fff5dc}}</style></head><body><main>
<small>NEUROAI / v2.3.0 / OFFLINE RESEARCH</small><h1>Adaptive risk allocation &amp; causal evidence accumulation</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-person folds</div><div><strong>{noise['0']['original_windows']:,}</strong>Labeled E windows per condition</div><div><strong>{d['rest_split']['test_recordings']}</strong>Real rest recordings</div><div><strong>{d['timings']['benchmark_wall_seconds']:.1f}s</strong>CPU benchmark</div></div>
<p class="note">Equal prespecified empirical budget caps do not establish equal independent E risk. The half-budget variant was fixed before E. No hardware, verified intent or safety guarantee. Longer histories and dwell trade response time for evidence.</p>
{table("Exact decision counts and rates — independent E",["Condition","Method","Idle false count","Wrong movement count","Correct movement count","Idle false / idle","Wrong movement / active","Correct movement / active","Positive output precision","Coverage (all original)"],joint)}
<p>Positive precision = correct positive / all positive, including idle false; undefined for no positive labels. Windows overlap. Class methods all abstain or emit positive labels.</p>
{table("Same-observed-risk diagnostic vs refit v2.2",["Condition","Method","Additional correct windows","Both idle & direction rates no higher?","Both trial risks no higher?","Correct-active change (percentage points)"],comparison)}
<p>Comparison is descriptive, not E-based policy selection, confidence inference or a prospective risk guarantee. Check rest separately.</p>
{table("Trial outcomes",["Condition","Method","Idle any false","Active any correct","Active any wrong","Active clean-correct","Active no positive"],trial)}
<p>Clean-correct means at least one correct and no wrong positive during active windows, not whole-trial accuracy.</p>
{table("Per-true-class exact counts",["Condition","Method","True class","Valid","Correct","Wrong","Missing/idle","Recall","Wrong fraction"],classrows)}
{table("External rest",["Method","Open active count/rate","Open recordings","Open class counts","Closed active count/rate","Closed recordings","Closed class counts"],rr)}
<p>Same 40 records replayed against nine models; repeated overlapping observations are not independent commands.</p>
{table("Frozen adaptive shares and history selections (counts across nine folds)",["Method","Class","Share × folds","History × folds","Primary passes","Any tier passes","Primary","Guarded","Conservative","Off"],pol)}
{table("Max observed fraction of allocated budget by class",["Method","Class","Select idle","Select idle trial","Select rest","Select wrong","Select wrong trial","Audited idle","Audited idle trial","Audited rest","Audited wrong","Audited wrong trial"],audit)}
<p>Selection must be ≤80%; selected audit tiers ≤100% of allocated cap. A pass can be silent. All five risk types share one allocation per class. The same audit records check precommitted alternatives.</p>
<h2>Limitations</h2><p>No cross-session adaptive refit beyond existing chronological T heads, no prospective cohort, no verified intent, no measured natural EOG/EMG artifact ground truth, no real hardware. Historical baseline commit <code>{escape(d['control']['source_commit'])}</code>. See <a href="README.md">protocol</a> and <a href="metrics.json">aggregate metrics</a>.</p></main></body></html>"""
    Path(output_path).write_text(html,encoding="utf-8")
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v2.3.0");r=Path(p.parse_args().directory);generate(r/"metrics.json",r/"report.html")
if __name__=="__main__":main()
