"""Self-contained, aggregate-only v0.9 benchmark report."""
import argparse,json
from html import escape
from pathlib import Path

def report(d):
    old,new=(d["bnci2a"][v] for v in ("v08","v09"))
    pct=lambda x:f"{100*x:.2f}%" if x is not None else "n/a"
    fmt=lambda x:f"{x:.3f}" if x is not None else "n/a"
    rows=[("Five-state mean-participant BA",pct(old["five_state"]["mean_subject_balanced_accuracy"]),pct(new["five_state"]["mean_subject_balanced_accuracy"])),
          ("Pre-cue idle event rate",pct(old["idle_command_window_rate"]),pct(new["idle_command_window_rate"])),
          ("Unscored transition/artifact events",str(old["unscored_command_events"]),str(new["unscored_command_events"])),
          ("Active command-window rate",pct(old["active_window_command_rate"]),pct(new["active_window_command_rate"])),
          ("Accuracy among active issued events",pct(old["active_issued_accuracy"]),pct(new["active_issued_accuracy"])),
          ("Correct active events",str(old["active_correct_commands"]),str(new["active_correct_commands"])),
          ("Trials with a correct command",pct(old["correct_trial_coverage"]),pct(new["correct_trial_coverage"])),
          ("Median first correct delay, s",fmt(old["median_first_correct_delay_s"]),fmt(new["median_first_correct_delay_s"]))]
    rests=[]
    for name,cohort in d["rest"].items():
        for k,r in cohort.items():
            rests.append((name,k.replace("_"," "),str(r["recordings"]),fmt(r["model_minutes"]),
                str(r["v08_events"]),str(r["v09_events"]),fmt(r["v08_events_per_model_minute"]),fmt(r["v09_events_per_model_minute"])))
    def table(head,items):
        return "<table><thead><tr>"+"".join("<th>"+escape(c)+"</th>" for c in head)+"</tr></thead><tbody>"+"".join(
            "<tr>"+"".join("<td>"+escape(c)+"</td>" for c in r)+"</tr>" for r in items)+"</tbody></table>"
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuroAI v0.9.0 | Hybrid benchmark</title><style>
body{font:16px system-ui,sans-serif;background:#eef2f6;color:#172838;margin:0;padding:24px}main{max-width:1080px;margin:auto;background:#fff;padding:32px;border-radius:12px}h2{margin-top:2em}p{line-height:1.6}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:12px;text-align:left;border-bottom:1px solid #d7e1e8}th{background:#e8f0f5}.note{padding:15px;background:#edf3f6;border-left:4px solid #467b89}
</style><main><h1>NeuroAI v0.9.0: hybrid decoding</h1>"""+f"""
<p>{escape(d["protocol"])}</p>
<p>Compact EEGNet-inspired network: {d["network_parameters"]:,} trainable parameters. Inner training {d["neural_active_inner_training_windows"]:,} active windows; full T {d["neural_active_training_windows"]:,}. Classification neural fusion weight {d["classification_neural_weight"]:.2f}; command neural fusion weight {d["command_neural_weight"]:.2f}; {d["policy_candidate_count"]} T-validation threshold candidates.</p>
<h2>Historical BNCI 2a E regression</h2>
<div class="scroll">{table(["Metric","v0.8","v0.9"],rows)}</div>
<p>{new["continuous_windows"]:,} overlapping windows, {new["eligible_trials"]:,} eligible trials. Delay is measured from the predefined imagery interval start and conditional on a correct event, not computer processing time.</p>
<h2>External resting EEG</h2>
<div class="scroll">{table(["Cohort","Baseline","Files","Model-min","v0.8 events","v0.9 events","v0.8/min","v0.9/min"],rests)}</div>
<h2>Validation-only selection</h2><p>Policy: <code>{escape(json.dumps(d["policy"]))}</code></p>
<p>Constraints met on T: {d["validation_selected_policy"]["constraints_met"]}; active correct event rate {pct(d["validation_selected_policy"]["correct_active_event_rate"])}.</p>
<div class="note">E and matched rest are historical regression sets, not fresh blind motor-imagery subjects. The new baseline recordings were never used to select the model. Each rest recording is replayed across nine profiles, so model-minutes are exposure denominators, not unique minutes. Accepted accuracy is conditional on emitting an event. Unscored transition/artifact events are not all actual false commands. No medical or safety-critical control claim.</div>
<p>The local dashboard renders synthetic or explicitly supplied recorded signals; no raw data or individual model parameters are published.</p></main></html>"""

def main():
    p=argparse.ArgumentParser();p.add_argument("--directory",default="reports/v0.9.0");a=p.parse_args()
    folder=Path(a.directory);d=json.loads((folder/"metrics.json").read_text());(folder/"report.html").write_text(report(d))
if __name__=="__main__":main()
