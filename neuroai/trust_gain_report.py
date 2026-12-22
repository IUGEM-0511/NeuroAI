"""Offline v2.5 aggregate report; no raw EEG or personal parameters."""
import argparse,json
from pathlib import Path
from html import escape
from .expert_fusion_report import CONDITIONS
from .robust_activity_report import pct,table
from .tiered_risk_report import positive_precision,CHANNELS
from .trust_gain import VARIANTS,REFERENCE
from .protected_evidence_report import NAMES as OLD_NAMES

NAMES={**OLD_NAMES,"meta_veto":"Trust veto only","meta_additive":"Trust additive recovery","meta_net":"Trust net gain"}

def strict(z):
    p=z["protection_vs_reference"]
    return p["extra_correct"]>0 and max([p["extra_idle"],p["extra_false_trials"],p["extra_wrong_trials"],*[n for r in p["wrong_pair_delta"] for n in r],*[n for r in p["wrong_pair_trial_delta"] for n in r]])<=0

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="2.5.0" or d["participants"]!=9 or set(d["noise"])!=set(CONDITIONS) or set(d["policies"])!=set(NAMES):
        raise ValueError("Incomplete v2.5 metrics.")
    joint=[];deltas=[];classes=[];pairs=[];trials=[];diagnostics=[];rest=[];approval=[];stage=[]
    for k,condition in CONDITIONS.items():
        r=d["noise"][k];diag=r["detector"]
        diagnostics.append([condition,diag["n"],diag["correct"],f'{diag["auroc"]:.4f}' if diag["auroc"] is not None else "undefined",f'{diag["average_precision"]:.4f}' if diag["average_precision"] is not None else "undefined"])
        for m,name in NAMES.items():
            z=r["methods"][m];j=z["joint"];e=z["direction"];t=z["trial"];p=z["protection_vs_reference"]
            joint.append([condition,name,sum(e["confusion"][0][2:]),e["wrong"],e["correct"],pct(j["idle_active_fraction_quality_valid"]),pct(e["wrong_active_fraction"]),pct(e["correct_active_fraction"]),pct(positive_precision(z))])
            trials.append([condition,name,t["false_trials"],t["wrong_trials"],t["clean_correct_trials"],t["miss_trials"]])
            if m in VARIANTS or m==REFERENCE:
                for c,v in e["by_class"].items():classes.append([condition,name,CHANNELS[c],v["n"],v["correct"],v["wrong"],z["emitted_false_by_class"][int(c)-1],v["miss_or_idle"]])
            if m in VARIANTS:
                deltas.append([condition,name,*z["changes"],p["extra_correct"],p["extra_idle"],"/".join(map(str,p["extra_wrong_by_true"])),"/".join(map(str,p["extra_false_by_emitted"])),p["extra_false_trials"],p["extra_wrong_trials"],"yes" if strict(z) else "no",z["strict_improvement_folds"]])
                for y in range(5):
                    pairs.append([condition,name,"idle" if y==0 else CHANNELS[str(y)],*p["wrong_pair_delta"][y],*p["wrong_pair_trial_delta"][y]])
    for m,name in NAMES.items():
        row=[name]
        for eye in ("eyes_open","eyes_closed"):
            t=d["external_rest_test"][eye]["methods"][m];row.extend([t["active"],t["recordings_with_active"],"/".join(map(str,t["by_class"]))])
        rest.append(row)
        for c,z in d["policies"][m]["by_class"].items():
            approval.append([name,CHANNELS[c],z["gate_candidates"],z["any_pass"],*[z["selected_counts"].get(str(i),0) for i in (0,1,2)],z["selected_counts"].get("off",0)])
            if m in VARIANTS:
                for st in ("selection","audit"):
                    a=z[st];stage.append([name,CHANNELS[c],st,"/".join(map(str,a["correct_gain_by_condition"])),a["error_reduction"],*[a[x] for x in ("removed_correct","removed_negative","added_correct","added_negative")]])
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v2.5 trust and net gain</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;color:#172c3e;background:#f5f8fa;margin:0;padding:2rem}}main{{max-width:1380px;margin:auto}}h1{{font-size:clamp(1.7rem,4vw,2.6rem);line-height:1.1}}table{{border-collapse:collapse;background:white;width:100%;text-align:left}}td,th{{border-bottom:1px solid #dae3eb;padding:.55rem}}thead{{background:#e0edf1;font-size:.85rem}}.scroll{{overflow:auto}}.facts{{display:flex;flex-wrap:wrap;gap:1rem}}.facts div{{flex:1;min-width:10rem;background:white;border:1px solid #cddde5;padding:1rem;border-radius:.5rem}}.facts strong{{display:block;font-size:1.6rem}}small{{color:#526879}}.note{{border-left:4px solid #ad761a;padding:0.7rem 1rem;background:#fff5dc}}</style></head><body><main>
<small>NEUROAI / v2.5.0 / OFFLINE RESEARCH</small><h1>Independent error detection &amp; class-level empirical net gain</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-person folds</div><div><strong>{d['noise']['0']['original_windows']:,}</strong>Labeled E windows per condition</div><div><strong>{d['rest_split']['test_recordings']}</strong>Held-out rest recordings</div><div><strong>{d['timings']['benchmark_wall_seconds']:.1f}s</strong>CPU benchmark</div></div>
<p class="note">The score is not a calibrated probability of correct intent or real-world safety. Independent fitting uses the same T4 phase as mixture calibration, but independent raw expert outputs without fitted mixtures. Finite gate/audit constraints may fail on E. No new prospective cohort or hardware integration.</p>
{table("Correctness-ranking diagnostic — E reference positive outputs",["Condition","Reference positives","Correct","AUROC","Average precision"],diagnostics)}
<p>Positive class means correct reference output; reference includes idle false positives. AUROC measures ranking, not calibration. The reference positive precision is the no-skill average-precision baseline; no E thresholds fitted.</p>
{table("Exact E outcomes",["Condition","Method","Idle false","Wrong movement","Correct movement","Idle false / idle","Wrong / active","Correct / active","Positive precision"],joint)}
{table("Changes vs fresh v2.4 separated reference",["Condition","Method","Removed correct","Removed negative","Added correct","Added negative","Net correct","Extra idle","Extra wrong by true L/R/F/T","Extra false by output L/R/F/T","Extra idle trials","Extra wrong trials","Strict task improvement?","Strict folds / 9"],deltas)}
<p>Strict task improvement requires more correct windows and nonincreasing every exact wrong-pair window and trial count, and pooled idle/wrong trial counts. Check rest separately. A fold-level result is descriptive; neither pooled nor fold criteria establish a statistical bound. No relabeling.</p>
{table("Exact wrong-pair deltas (zero diagonal, output columns L/R/F/T)",["Condition","Method","True state","Window L","Window R","Window F","Window T","Trial L","Trial R","Trial F","Trial T"],pairs)}
{table("Per-class outcomes",["Condition","Method","True/emitted class","True windows","Correct","Wrong of true class","False of emitted class","Miss"],classes)}
{table("Trial outcomes",["Condition","Method","False idle trials","Wrong active trials","Clean-correct trials","No positive trials"],trials)}
{table("Held-out rest",["Method","Open active","Open recordings","Open output L/R/F/T","Closed active","Closed recordings","Closed output L/R/F/T"],rest)}
<p>40 real recordings replayed against nine models; window and recording reuse is correlated.</p>
{table("Class-wise gate and audit (0–2 are fixed candidate priorities)",["Method","Class","Gate candidate families","Audit approvals","0","1","2","Unchanged/off"],approval)}
{table("Approved trust rules — gate and audit empirical changes",["Method","Class","Stage","Net correct by condition","Error reduction","Removed correct","Removed negative","Added correct","Added negative"],stage)}
<p>Protection is checked in every directional/quality cell, and preserves wrong trial identities per true/emitted pair, on calibration/audit only. Approved policies need nonnegative correct gain per condition and some useful change. Counts here refer to candidate changes, not E. Baseline primary gate vs audited reference on T6. Same audit selects among up to 3 precommitted candidates. No claim of risk-free operation.</p>
<p>Historical source <code>{escape(d['control']['source_commit'])}</code>. <a href="README.md">Full protocol</a> · <a href="metrics.json">Aggregate metrics</a>.</p></main></body></html>"""
    Path(output_path).write_text(html,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v2.5.0");r=Path(p.parse_args().directory);generate(r/"metrics.json",r/"report.html")
if __name__=="__main__":main()
