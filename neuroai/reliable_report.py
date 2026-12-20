"""Public aggregate-only report for v0.7."""
import argparse,json
from pathlib import Path


def pct(x):return "—" if x is None else f"{x:.2%}"


def render(directory,reference="benchmarks/v0.6.0/metrics.json"):
    d=Path(directory);m=json.loads((d/"metrics.json").read_text())
    old=json.loads(Path(reference).read_text())["bnci2a"];new=m["bnci2a"]
    comps=[("Five-state mean participant BA",pct(old["five_state"]["mean_subject_balanced_accuracy"]),pct(new["five_state"]["mean_subject_balanced_accuracy"])),
           ("Pre-cue idle command-event rate",pct(old["idle_command_window_rate"]),pct(new["idle_command_window_rate"])),
           ("Unscored transition/artifact commands",f'{old["unscored_command_events"]:,}',f'{new["unscored_command_events"]:,}'),
           ("Active command-window rate",pct(old["active_window_command_rate"]),pct(new["active_window_command_rate"])),
           ("Accuracy among active issued commands",pct(old["active_issued_accuracy"]),pct(new["active_issued_accuracy"]))]
    rows="".join(f"<tr><td>{k}</td><td>{a}</td><td>{b}</td></tr>" for k,a,b in comps)
    rest=""
    for name,r in m["independent_rest"].items():
        old_rate=r["old_events_per_model_minute"]
        old_text="—" if old_rate is None else f"{old_rate:.3f}"
        rest+=f'<tr><td>{name.replace("_"," ").title()}</td><td>{r["recordings"]}</td><td>{r["model_minutes"]:.1f}</td><td>{old_text}</td><td>{r["new_events_per_model_minute"]:.3f}</td></tr>'
    p=m["policy"];v=m["policy_validation"]
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v0.7 | Reliability benchmark</title>
<style>
:root{{--ink:#172d3a;--muted:#546b78;--line:#d6e2e6;--accent:#126f77}}*{{box-sizing:border-box}}body{{font:16px/1.6 system-ui,sans-serif;margin:0;background:#f4f8f9;color:var(--ink)}}main{{max-width:1050px;margin:auto;padding:34px 20px}}header{{border-bottom:1px solid var(--line);padding-bottom:22px}}h1{{font-size:2.3rem;line-height:1.15;margin:8px 0}}h2{{font-size:1.35rem;margin:32px 0 12px}}p{{color:var(--muted)}}.eyebrow{{font-size:.85rem;font-weight:700;color:var(--accent)}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:14px}}article{{background:white;border:1px solid var(--line);border-radius:8px;padding:18px}}small{{display:block;color:var(--muted)}}strong{{color:var(--accent);font-size:1.65rem;display:block}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;background:white}}td,th{{padding:12px;border-bottom:1px solid var(--line);text-align:left}}th{{font-size:.9rem;color:var(--muted)}}.note{{background:#fff3dc;border-left:4px solid #d3a047;padding:14px}}footer{{margin:32px 0;color:var(--muted);font-size:.9rem}}a{{color:var(--accent)}}
</style></head><body><main><header><div class="eyebrow">NeuroAI / v0.7.0</div><h1>Reliable EEG command gating</h1><p>Transition-aware training · release-to-rearm · independent recorded resting EEG · optional LSL input</p></header>
<h2>Matched cross-session regression</h2><div class="cards"><article><small>Pre-cue idle command events</small><strong>{new["idle_command_events"]:,}</strong></article><article><small>Unscored transition/artifact commands</small><strong>{new["unscored_command_events"]:,}</strong></article><article><small>Active issued-command accuracy</small><strong>{pct(new["active_issued_accuracy"])}</strong></article></div>
<div class="scroll"><table><thead><tr><th>BNCI 2a E metric</th><th>v0.6</th><th>v0.7</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">The 2a E stream is a historical regression cohort. Pre-cue idle is a proxy; transition/artifact windows have no precise class labels. Lower command-event rates can result from abstaining more. Active coverage and conditional accuracy must be read together.</p>
<h2>Independent real resting EEG</h2><div class="scroll"><table><thead><tr><th>Condition</th><th>Recordings</th><th>Model-minutes</th><th>v0.6 events/min</th><th>v0.7 events/min</th></tr></thead><tbody>{rest}</tbody></table></div>
<p>30 selected PhysioNet participants, both baseline recordings (60 files), nine fixed BNCI profiles per recording. A model-minute counts a profile × recording exposure, not separate participants or unique human recording minutes. Rest runs were not used in fitting or selection. This is a cross-dataset resting-state challenge, not clinical or home-use evidence.</p>
<h2>Frozen validation settings</h2><p>Intent covariance fusion weight {m["intent_covariance_weight"]:.2f}; active threshold {p["active"]:.2f}, intent threshold {p["intent"]:.2f}, margin {p["margin"]:.2f}, {p["dwell"]} consecutive candidates, cooldown {p["cooldown"]} windows, rearm after {p["release_windows"]} low-activity windows at ≤ {p["release"]:.2f}. T-only grid ({m["policy_grid_candidates"]} policies): idle event rate {pct(v["idle_event_rate"])}, transition proxy event rate {pct(v["transition_event_rate"])}, rest event rate {pct(v["rest_event_rate"])}. Source-validation constraints met: {v["constraints_met"]}.</p>
<footer>No physical devices controlled. No individual brain recordings, profiles, or individual metrics distributed. <a href="https://physionet.org/content/eegmmidb/1.0.0/">PhysioNet EEGMMIDB</a> · <a href="https://www.bbci.de/competition/iv/desc_2a.pdf">BNCI 2a protocol</a></footer></main></body></html>'''
    (d/"report.html").write_text(page,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--directory",default="reports/v0.7.0")
    p.add_argument("--reference",default="benchmarks/v0.6.0/metrics.json")
    a=p.parse_args();render(a.directory,a.reference)
