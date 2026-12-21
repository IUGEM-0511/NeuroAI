"""Offline aggregate risk audit report; no individual EEG or model parameters."""
import argparse,json
from pathlib import Path
from html import escape
from .expert_fusion_report import NAMES as HISTORY,CONDITIONS
from .robust_activity_report import pct,table

NEW={"one_run_risk":"v2.1 one-run risk","three_run_quality":"v2.1 three-run quality only",
     "three_run_risk":"v2.1 three-run risk","three_run_tight":"v2.1 three-run tight risk",
     "three_run_pre_audit":"v2.1 pre-audit (diagnostic only)"}
NAMES={**HISTORY,**NEW}

def accepted_error_bounds(method):
    """Exact accepted error/all original; conservative upper bound on wrong
    active-class output/valid active (also counts accepted idle on active).
    Derivable from the same aggregate denominators, not a new experiment.
    """
    z=method["joint"];counts=[sum(row) for row in method["forced"]["confusion_matrix"]]
    active=sum(counts[1:]);accepted_active=sum(n*c for n,c in zip(counts[1:],z["class_coverage_quality_valid"][1:]))
    return max(0.,z["coverage_all"]-z["correct_fraction_all"]),max(0.,accepted_active/active-z["correct_active_fraction_quality_valid"])

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="2.1.0" or d["participants"]!=9 or set(d["noise"])!=set(CONDITIONS) or set(d["policies"])!=set(NEW):
        raise ValueError("Incomplete v2.1 metrics.")
    noise=d["noise"];rest=d["external_rest_test"]
    force=[];joint=[];trial=[];stages=[];rr=[];audit=[]
    for m,name in NAMES.items():
        force.append([name,*[pct(noise[k]["methods"][m]["forced"]["mean_subject_balanced_accuracy"]) if m in noise[k]["methods"] else "—" for k in CONDITIONS]])
        for k,c in CONDITIONS.items():
            if m not in noise[k]["methods"]:continue
            x=noise[k]["methods"][m];z=x["joint"]
            joint.append([name,c,*[pct(z[f]) for f in ("coverage_all","accepted_accuracy","idle_active_fraction_quality_valid","correct_active_fraction_quality_valid")],*[pct(v) for v in accepted_error_bounds(x)]])
            if m in NEW:
                t=x["trial"];trial.append([name,c,f"{t['false_trials']}/{t['idle_trials']}",pct(t["idle_trial_any_false"]),f"{t['correct_trials']}/{t['active_trials']}",pct(t["active_trial_any_correct"])])
                s=noise[k]["stages"][m];stages.append([name,c,f"{s['activity_auc_pooled']:.3f}",pct(s["activity_mean_subject_ba"]),pct(s["motor_mean_subject_ba"])])
        row=[name]
        for e in ("eyes_open","eyes_closed"):
            z=rest[e]["methods"][m];row.extend([f"{pct(z['active_fraction_all'],4)} ({z['active']})",z.get("active_bouts","—"),z.get("recordings_with_active","—")])
        rr.append(row)
    for m,z in d["policies"].items():
        audit.append([NEW[m],z["enabled_folds"],z["audit_pass_folds"] if z["audit_pass_folds"] is not None else "bypassed",
                      str(z["fusion_counts"]),str(z["vote_counts"]),pct(z["idle_limit"]),
                      pct(z["max_selection_idle"]),pct(z["max_selection_trial"]),pct(z["max_selection_rest"],4),
                      pct(z["max_pre_veto_audit_idle"]),pct(z["max_pre_veto_audit_trial"]),pct(z["max_pre_veto_audit_rest"],4)])
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v2.1 risk-constrained fusion</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;color:#172c3e;background:#f5f8fa;margin:0;padding:2rem}}main{{max-width:1380px;margin:auto}}h1{{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.1}}table{{border-collapse:collapse;background:white;width:100%;text-align:left}}td,th{{border-bottom:1px solid #dae3eb;padding:.55rem}}thead{{background:#e0edf1;font-size:.85rem}}.scroll{{overflow:auto}}.facts{{display:flex;flex-wrap:wrap;gap:1rem}}.facts div{{flex:1;min-width:10rem;background:white;border:1px solid #cddde5;padding:1rem;border-radius:.5rem}}.facts strong{{display:block;font-size:1.6rem}}small{{color:#526879}}.note{{border-left:4px solid #ad761a;padding:0.7rem 1rem;background:#fff5dc}}</style></head><body><main>
<small>NEUROAI / v2.1.0 / OFFLINE RESEARCH</small><h1>Risk-constrained fusion &amp; personal learning</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-person folds</div><div><strong>{noise['0']['original_windows']:,}</strong>Labeled E windows per condition</div><div><strong>{d['rest_split']['test_recordings']}</strong>Real rest recordings</div><div><strong>{d['timings']['benchmark_wall_seconds']:.1f}s</strong>CPU benchmark</div></div>
<p class="note">The audit gate is a veto, not a safety guarantee. The pre-audit diagnostic explicitly ignores the veto; do not treat it as an eligible policy. Audit budgets are empirical and may be exceeded on E. Historical controls were not refit; v2.1 uses additional supervised target-run labels.</p>
<h2>Personal adaptation</h2><p>Mean labeled training windows: one-run {d['personal_training']['mean_labeled_windows']['1']:.1f}; three-run {d['personal_training']['mean_labeled_windows']['3']:.1f} (including perturbation copies). Mixture, gate, audit and test all have separate data. No post-audit retuning.</p>
{table("Policy selection and audit (worst observed group risk before veto)",["Policy","Enabled / 9","Audit passes / 9","Fusion counts","Vote counts","Idle budget","Selection idle","Selection trial","Selection rest","Audit idle","Audit trial","Audit rest"],audit)}
<p>Selection uses 80% of each budget. Audit uses full budget. Per-condition idle-window limit 5% (tight 2.5%); idle-trial any-false limit double; rest limit 0.5% per supported group or recording.</p>
{table("Forced five-class balanced accuracy",["Method",*CONDITIONS.values()],force)}
{table("Independent E classification with abstention",["Method","Condition","Coverage (all original)","Accepted accuracy","Idle as active (valid idle)","Correct active (valid active)","Any accepted error (all original)","Wrong motor upper bound (valid active)"],joint)}
<p>Wrong motor upper bound = fraction of valid active reference windows with an accepted but wrong label, including incorrect idle labels. Actual wrong-direction output may be lower; it is not identified separately by these aggregate metrics. Selection directly constrains idle and rest false activity, not directional mistakes.</p>
{table("Trial-level outcomes (new methods only)",["Method","Condition","False / idle trials","Any false","Correct / active trials","Any correct"],trial)}
<p>Each trial is counted once per condition; overlapping windows are not independent. One correct window does not establish whole-trial correctness.</p>
{table("Separate activity and motor stages",["Method","Condition","Pooled activity AUC","Binary mean-person BA","Motor mean-person BA"],stages)}
{table("Held-out rest: active outputs / all model-window passes",["Method","Open active (count)","Open bouts","Open records with active","Closed active (count)","Closed bouts","Closed records with active"],rr)}
<p>Same 40 rest recordings evaluated across nine models. Bouts and recording passes are not commands or independent participants; rest lacks verified momentary intent.</p>
<h2>Limitations</h2><p>No prospective cohort, confirmed intent, real hardware or clinical validation. Measured EOG waveform injection uses artificial coupling; no measured EMG stress data. Historical controls from <code>{escape(d['control']['source_commit'])}</code>; unchanged virtual SDK. See <a href="README.md">protocol</a> and <a href="metrics.json">metrics</a>.</p></main></body></html>"""
    Path(output_path).write_text(html,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v2.1.0")
    r=Path(p.parse_args().directory);generate(r/"metrics.json",r/"report.html")

if __name__=="__main__":main()
