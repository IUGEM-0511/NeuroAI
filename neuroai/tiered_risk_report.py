"""Offline v2.2 aggregate report; no individual EEG or model parameters."""
import argparse,json
from pathlib import Path
from html import escape
from .expert_fusion_report import CONDITIONS
from .robust_activity_report import pct,table

NAMES={"matched_quality":"v2.1 refit quality","matched_joint":"v2.1 refit joint","matched_tight":"v2.1 refit tight",
       "class_primary":"v2.2 independent primary","class_fallback":"v2.2 class fallback"}
CHANNELS={"1":"Left hand","2":"Right hand","3":"Feet","4":"Tongue"}
RISKS=("idle","idle_trial","rest","wrong","wrong_trial")

def positive_precision(z):
    """Correct positive outputs divided by all positive outputs, including idle false."""
    cm=z["direction"]["confusion"];n=sum(sum(row[2:]) for row in cm)
    return z["direction"]["correct"]/n if n else None

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="2.2.0" or d["participants"]!=9 or set(d["noise"])!=set(CONDITIONS):raise ValueError("Incomplete v2.2 metrics.")
    noise=d["noise"];rest=d["external_rest_test"]
    joint=[];trial=[];classrows=[];restrows=[];tierrows=[];audit=[];control=[]
    for k,c in CONDITIONS.items():
        for m,name in NAMES.items():
            z=noise[k]["methods"][m];x=z["joint"];e=z["direction"];t=z["trial"]
            joint.append([c,name,pct(x["idle_active_fraction_quality_valid"]),pct(e["wrong_active_fraction"]),pct(e["correct_active_fraction"]),pct(e["miss_or_idle"]/e["active_n"]),pct(e["wrong_positive_all_fraction"]),pct(positive_precision(z)),pct(x["coverage_all"]),pct(x["accepted_accuracy"])])
            trial.append([c,name,f"{t['false_trials']}/{t['idle_trials']}",pct(t["idle_trial_any_false"]),pct(t["active_trial_any_correct"]),pct(t["active_trial_any_wrong"]),pct(t["active_trial_clean_correct"]),pct(t["active_trial_no_positive"])])
            for cl,v in e["by_class"].items():classrows.append([c,name,CHANNELS[cl],v["n"],v["correct"],v["wrong"],v["miss_or_idle"],pct(v["recall"]),pct(v["wrong_fraction"])])
            if m.startswith("matched"):
                old={"matched_quality":"three_run_quality","matched_joint":"three_run_risk","matched_tight":"three_run_tight"}[m];h=noise[k]["historical"][old]
                control.append([c,name,pct(z["forced"]["mean_subject_balanced_accuracy"]),pct(h["idle_active_fraction_quality_valid"]),pct(x["idle_active_fraction_quality_valid"]),pct(h["correct_active_fraction_quality_valid"]),pct(e["correct_active_fraction"])])
    for m,name in NAMES.items():
        row=[name]
        for e in ("eyes_open","eyes_closed"):
            z=rest[e]["methods"][m];row.extend([f"{pct(z['active_fraction_all'],4)} ({z['active']})",z["recordings_with_active"],"/".join(map(str,z["by_class"]))])
        restrows.append(row)
    for c,z in d["tiers"].items():
        tierrows.append([CHANNELS[c],z["primary_pass"],z["any_pass"],*[z["selected_counts"].get(t,0) for t in ("primary","guarded","conservative","off")]])
        for t in ("primary","guarded","conservative"):
            a=z[t];audit.append([CHANNELS[c],t,a["audit_pass_folds"],*[pct(a["max_selection"][k],3) for k in RISKS],*[pct(a["max_pre_veto_audit"][k],3) for k in RISKS]])
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v2.2 class risk and fallback</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;color:#172c3e;background:#f5f8fa;margin:0;padding:2rem}}main{{max-width:1380px;margin:auto}}h1{{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.1}}table{{border-collapse:collapse;background:white;width:100%;text-align:left}}td,th{{border-bottom:1px solid #dae3eb;padding:.55rem}}thead{{background:#e0edf1;font-size:.85rem}}.scroll{{overflow:auto}}.facts{{display:flex;flex-wrap:wrap;gap:1rem}}.facts div{{flex:1;min-width:10rem;background:white;border:1px solid #cddde5;padding:1rem;border-radius:.5rem}}.facts strong{{display:block;font-size:1.6rem}}small{{color:#526879}}.note{{border-left:4px solid #ad761a;padding:0.7rem 1rem;background:#fff5dc}}</style></head><body><main>
<small>NEUROAI / v2.2.0 / OFFLINE RESEARCH</small><h1>Class-specific risk &amp; precommitted fallback</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-person folds</div><div><strong>{noise['0']['original_windows']:,}</strong>Labeled E windows per condition</div><div><strong>{d['rest_split']['test_recordings']}</strong>Real rest recordings</div><div><strong>{d['timings']['benchmark_wall_seconds']:.1f}s</strong>CPU benchmark</div></div>
<p class="note">Empirical risk constraints are not safety guarantees. No E-based policy tuning. Audit chooses among frozen alternatives on the same audit records. Class policies output movement or abstain, never explicit idle. Do not confuse fewer false labels with improved correct-active recall.</p>
{table("Exact decision outcomes — independent E",["Condition","Method","Idle as active","Wrong movement / active","Correct movement / active","Missing or idle / active","All wrong positive / all valid","Positive output precision","Coverage (all original)","Accuracy of accepted labels"],joint)}
<p>Class policies have a different accepted label set (positive movement only); coverage and accepted accuracy should not be directly compared to controls that also classify idle. Positive-output precision (correct positive / all positive, including idle false), wrong-positive rates and correct-active rates are directly comparable. No positives means undefined precision.</p>
{table("Trial outcomes — independent E",["Condition","Method","False idle trials","Idle any false","Active any correct","Active any wrong","Active clean-correct","Active no positive"],trial)}
<p>Clean-correct = at least one correct movement window and no wrong positive movement during active windows of the trial. It does not assert every window was correctly classified.</p>
{table("Per-true-class movement errors",["Condition","Method","True class","Valid windows","Correct","Wrong positive","Missing or idle","Recall","Wrong fraction"],classrows)}
{table("Rest evaluation",["Method","Open active (count)","Open records with active","Open class counts 1/2/3/4","Closed active (count)","Closed records with active","Closed class counts 1/2/3/4"],restrows)}
<p>40 rest recordings replayed against nine models; repeated, overlapping window passes are dependent. Rest has no verified momentary intent.</p>
{table("Independent audit tier selection across 9 participants",["Class","Primary passes","Any tier passes","Primary selected","Guarded selected","Conservative selected","Off"],tierrows)}
{table("Worst observed per-emitted-class survival risks before veto",["Class","Tier","Audit pass folds","Select idle","Select idle trial","Select rest","Select direction","Select direction trial","Audit idle","Audit idle trial","Audit rest","Audit direction","Audit direction trial"],audit)}
<p>Per emitted class budgets: idle 1.25%, idle trial 2.5%, rest 0.125%, direction 2% by other true class, direction trial 4%. Selection uses 80%. A primary pass may emit no movement; counts are not recall.</p>
{table("Fresh refit controls vs prior stored v2.1",["Condition","Method","Refit forced BA","Historical idle false","Refit idle false","Historical correct active","Refit correct active"],control)}
<h2>Limitations</h2><p>Finite chronological calibration/audit records, no formal statistical bounds, no prospective cohort, measured EOG artificially coupled rather than natural artifact ground truth, no measured EMG, no verified intent or real-world hardware. Historical control commit <code>{escape(d['control']['source_commit'])}</code>. See <a href="README.md">protocol</a> and <a href="metrics.json">aggregate metrics</a>.</p></main></body></html>"""
    Path(output_path).write_text(html,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v2.2.0");r=Path(p.parse_args().directory);generate(r/"metrics.json",r/"report.html")
if __name__=="__main__":main()
