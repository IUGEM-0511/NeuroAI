"""Offline aggregate v2.4 report; no EEG or individual policy parameters."""
import argparse,json
from pathlib import Path
from html import escape
from .expert_fusion_report import CONDITIONS
from .robust_activity_report import pct,table
from .tiered_risk_report import positive_precision,CHANNELS
from .protected_evidence import METHODS,RECOVERY

NAMES=dict(matched_v22="v2.2 matched",temporal_only="v2.3 temporal",risk_only="Zero-negative rescue (no separate verifier)",
           held_expert="Separate expert rescue",separated="Separated spatial/time rescue")

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="2.4.0" or d["participants"]!=9 or set(d["noise"])!=set(CONDITIONS) or set(d["policies"])!=set(METHODS):
        raise ValueError("Incomplete v2.4 metrics.")
    noise=d["noise"];rest=d["external_rest_test"]
    joint=[];classrows=[];classes=[];deltas=[];trials=[];rr=[];ps=[];audit=[]
    for k,condition in CONDITIONS.items():
        for m,name in NAMES.items():
            z=noise[k]["methods"][m];x=z["joint"];e=z["direction"];t=z["trial"];cm=e["confusion"];p=z["protection_vs_v22"]
            joint.append([condition,name,sum(cm[0][2:]),e["wrong"],e["correct"],pct(x["idle_active_fraction_quality_valid"]),pct(e["wrong_active_fraction"]),pct(e["correct_active_fraction"]),pct(positive_precision(z))])
            trials.append([condition,name,t["false_trials"],t["wrong_trials"],t["clean_correct_trials"],t["miss_trials"],pct(t["active_trial_clean_correct"])])
            for c,v in e["by_class"].items():
                classrows.append([condition,name,CHANNELS[c],v["n"],v["correct"],v["wrong"],v["miss_or_idle"],z["emitted_false_by_class"][int(c)-1]])
            if m!="matched_v22":
                risk=[p["extra_idle"],*p["extra_wrong_by_true"],*p["extra_false_by_emitted"],p["extra_false_trials"],p["extra_wrong_trials"]]
                deltas.append([condition,name,p["extra_correct"],p["extra_idle"],"/".join(map(str,p["extra_wrong_by_true"])),"/".join(map(str,p["extra_false_by_emitted"])),p["extra_false_trials"],p["extra_wrong_trials"],"yes" if max(risk)<=0 and p["extra_correct"]>0 else "no"])
    for m,name in NAMES.items():
        row=[name]
        for eye in ("eyes_open","eyes_closed"):
            r=rest[eye]["methods"][m]
            row.extend([r["active"],r["recordings_with_active"],"/".join(map(str,r["by_class"]))])
        rr.append(row)
        for c,z in d["policies"][m]["by_class"].items():
            ps.append([name,CHANNELS[c],z["gate_candidates"],z["any_pass"],*[z["selected_counts"].get(t,0) for t in ("primary","guarded","conservative","off")],", ".join(f"{k or 'none'} × {v}" for k,v in z["verifiers"].items()),", ".join(f"{k} × {v}" for k,v in z["histories"].items())])
            if m in RECOVERY:
                a=z["approved_evidence"]
                audit.append([name,CHANNELS[c],z["any_pass"],a["max_gate_negative"],a["max_audit_negative"],a["sum_gate_correct"],a["sum_audit_correct"]])
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v2.4 protected recovery</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;color:#172c3e;background:#f5f8fa;margin:0;padding:2rem}}main{{max-width:1380px;margin:auto}}h1{{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.1}}table{{border-collapse:collapse;background:white;width:100%;text-align:left}}td,th{{border-bottom:1px solid #dae3eb;padding:.55rem}}thead{{background:#e0edf1;font-size:.85rem}}.scroll{{overflow:auto}}.facts{{display:flex;flex-wrap:wrap;gap:1rem}}.facts div{{flex:1;min-width:10rem;background:white;border:1px solid #cddde5;padding:1rem;border-radius:.5rem}}.facts strong{{display:block;font-size:1.6rem}}small{{color:#526879}}.note{{border-left:4px solid #ad761a;padding:0.7rem 1rem;background:#fff5dc}}</style></head><body><main>
<small>NEUROAI / v2.4.0 / OFFLINE RESEARCH</small><h1>Category risk protection &amp; independent evidence verification</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-person folds</div><div><strong>{noise['0']['original_windows']:,}</strong>Labeled E windows per condition</div><div><strong>{d['rest_split']['test_recordings']}</strong>Held-out rest recordings</div><div><strong>{d['timings']['benchmark_wall_seconds']:.1f}s</strong>CPU replay</div></div>
<p class="note">Zero incremental observed errors on gate/audit do not guarantee zero errors on E. Both the false-positive destination class and the actual true movement class must be checked. Original labels cannot be overwritten; a recovery can nonetheless introduce new mistakes. The independent expert is excluded from its proposer but trained on related data; the lagged spatial verifier has disjoint samples from the current pooled proposal, not necessarily from preceding dwell checks. No verified intent or physical commands.</p>
{table("Independent E: exact decisions",["Condition","Method","Idle false","Wrong movement","Correct movement","Idle false / idle","Wrong / active","Correct / active","Positive precision"],joint)}
{table("Strict per-class protection diagnostic vs matched v2.2",["Condition","Method","Extra correct","Extra idle","Extra wrong by true class L/R/F/T","Extra false by emitted class L/R/F/T","Extra idle false trials","Extra wrong trials","Strict task improvement?"],deltas)}
<p>Strict task improvement = more correct windows with no increases in idle false, any true-class wrong, any emitted-class false or pooled false/wrong trials. Rest is checked separately. These are descriptive E results, not policy selection.</p>
{table("Per-class confusion outcomes",["Condition","Method","Class","True windows","Correct","Wrong of true class","Miss","False outputs of emitted class"],classrows)}
{table("Trial outcomes",["Condition","Method","False idle trials","Wrong movement trials","Clean-correct trials","No positive trials","Clean-correct / active trials"],trials)}
{table("Held-out rest",["Method","Open active","Open recordings","Open emitted L/R/F/T","Closed active","Closed recordings","Closed emitted L/R/F/T"],rr)}
<p>Same 40 real rest recordings tested against nine models, correlated windows and repeated records.</p>
{table("Frozen tier approval",["Method","Class","Gate families","Audited","Primary","Guarded","Conservative","Off","Verifier selections","Histories"],ps)}
{table("Approved recovery evidence (aggregate; counts)",["Method","Class","Approved","Max gate negatives","Max audit negatives","Sum gate correct candidates","Sum audit correct candidates"],audit)}
<p>Approval requires a nonzero correct audit count, zero known negative windows on gate and audit, and shift support. Candidate positives can overlap the baseline or be suppressed by conflict; they are not recovered E counts. Unlabeled task intervals are not known negatives. Same audit checks prespecified tiers; no formal statistical bound.</p>
<p>Historical source <code>{escape(d['control']['source_commit'])}</code>. <a href="README.md">Full protocol</a> · <a href="metrics.json">Aggregate metrics</a>.</p></main></body></html>"""
    Path(output_path).write_text(html,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v2.4.0");r=Path(p.parse_args().directory);generate(r/"metrics.json",r/"report.html")
if __name__=="__main__":main()
