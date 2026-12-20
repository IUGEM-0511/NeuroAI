"""Render only aggregate v0.8 benchmark measurements to a standalone HTML report."""
import argparse,json
from pathlib import Path
from html import escape

def make_report(d):
    old,new=(d["bnci2a"][v] for v in ("v07","v08"))
    pct=lambda x:f"{100*x:.2f}%"
    fmt=lambda x:f"{x:.2f}" if x is not None else "n/a"
    rows=[("Five-state balanced accuracy",pct(old["five_state"]["mean_subject_balanced_accuracy"]),pct(new["five_state"]["mean_subject_balanced_accuracy"])),
        ("Pre-cue idle command rate",pct(old["idle_command_window_rate"]),pct(new["idle_command_window_rate"])),
        ("Unscored transition/artifact events",str(old["unscored_command_events"]),str(new["unscored_command_events"])),
        ("Active command-window rate",pct(old["active_window_command_rate"]),pct(new["active_window_command_rate"])),
        ("Accuracy among active issued events",pct(old["active_issued_accuracy"]),pct(new["active_issued_accuracy"])),
        ("Correct active events",str(old["active_correct_commands"]),str(new["active_correct_commands"])),
        ("Trials with a correct active command",pct(old["correct_trial_coverage"]),pct(new["correct_trial_coverage"])),
        ("Median first correct delay, seconds (conditional)",fmt(old["median_first_correct_delay_s"]),fmt(new["median_first_correct_delay_s"]))]
    rest=[]
    for cohort,states in d["rest"].items():
        for k,r in states.items():
            rest.append((cohort,k.replace("_"," "),str(r["recordings"]),fmt(r["model_minutes"]),
                         str(r["v07_events"]),str(r["v08_events"]),fmt(r["v07_events_per_model_minute"]),fmt(r["v08_events_per_model_minute"])))
    def table(head,rows):
        return "<table><thead><tr>"+"".join("<th>"+escape(c)+"</th>" for c in head)+"</tr></thead><tbody>"+"".join(
            "<tr>"+"".join("<td>"+escape(c)+"</td>" for c in r)+"</tr>" for r in rows)+"</tbody></table>"
    v=d["selected_policy_validation"]
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuroAI v0.8.0 benchmark</title><style>
body{font:16px system-ui,sans-serif;background:#f4f7fa;color:#182a3e;margin:0;padding:24px}
main{max-width:1080px;margin:auto;background:white;padding:32px;border-radius:12px}
h1{font-size:30px}h2{margin-top:2em}p,li{line-height:1.6}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}
th,td{padding:12px;text-align:left;border-bottom:1px solid #dce4ec}th{background:#e8f0f7}
.note{padding:16px;background:#f0f4f9;border-left:4px solid #366695}.scroll{overflow-x:auto}
</style><main><h1>NeuroAI v0.8.0: personalized decoding</h1>""" + f"""
<p>{escape(d["protocol"])}</p>
<p>{d["training_windows"]:,} T calibration windows; {d["policy_grid_candidates"]} policy candidates;
{d["personalized_policy_count"]} of {d["participants"]} thresholds changed relative to the global setting.
T validation constraints met: {v["constraints_met"]}.</p>
<h2>Paired historical cross-session E replay</h2>
<div class="scroll">{table(["Metric","v0.7","v0.8"],rows)}</div>
<p>{new["continuous_windows"]:,} overlapping continuous windows; {new["eligible_trials"]:,} eligible trials.
The delay is measured from the beginning of the predefined imagery interval (2.5 s after trial start), conditional on a correct event. This is not system processing latency.</p>
<h2>External recorded resting EEG</h2>
<div class="scroll">{table(["Cohort","Baseline","Files","Model-min","v0.7 events","v0.8 events","v0.7 / min","v0.8 / min"],rest)}</div>
<div class="note">No evaluation labels enter inference. E and the matched baseline cohort are historical regression evaluations; the new resting cohort was not used for fitting or policy selection. Each recording is replayed through nine frozen profiles; model-minutes are not unique recording minutes. Accepted-command accuracy is conditional on issue, and unscored transition/artifact events are not all known false commands. Not a medical device or validated safety controller.</div>
<h2>Selection</h2><p>Global policy: <code>{escape(json.dumps(d["global_policy"]))}</code></p>
<p>T validation: idle {pct(v["idle_event_rate"])}, transition {pct(v["transition_event_rate"])}, rest {pct(v["rest_event_rate"])}, correct active event rate {pct(v["correct_active_event_rate"])}.</p>
<p>Only aggregate measurements are included. See the accompanying benchmark README for reproduction.</p></main></html>"""

def main():
    p=argparse.ArgumentParser();p.add_argument("--directory",default="reports/v0.8.0");a=p.parse_args()
    folder=Path(a.directory);d=json.loads((folder/"metrics.json").read_text())
    (folder/"report.html").write_text(make_report(d))

if __name__=="__main__":main()
