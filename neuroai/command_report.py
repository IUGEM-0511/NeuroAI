"""Aggregate-only offline report for v0.6."""
import argparse
import json
from pathlib import Path


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def render(directory):
    d=Path(directory);m=json.loads((d/"metrics.json").read_text())
    a=m["bnci2a"];b=m["bnci2b"];f=a["five_state"];bm=b["metrics"]
    rows="".join(f'<tr><td>{name}</td><td><div class="bar"><i style="width:{v:.2%}"></i><span>{pct(v)}</span></div></td></tr>' for name,v in zip(m["labels"],f["class_recall"]))
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v0.6.0 | Command benchmark</title>
<style>
:root{{--ink:#152c3b;--muted:#526979;--line:#d8e4e9;--accent:#157a82}}*{{box-sizing:border-box}}body{{background:#f3f7f8;color:var(--ink);font:16px/1.6 system-ui,sans-serif;margin:0}}main{{max-width:1000px;margin:auto;padding:32px 20px}}h1{{font-size:2.3rem;margin:8px 0;line-height:1.1}}h2{{font-size:1.35rem;margin:32px 0 12px}}p{{color:var(--muted)}}header{{border-bottom:1px solid var(--line);padding-bottom:22px}}.eyebrow{{color:var(--accent);font-weight:700;font-size:.9rem}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}}article{{background:white;border:1px solid var(--line);border-radius:8px;padding:18px}}small{{display:block;color:var(--muted)}}strong{{font-size:1.65rem;display:block;color:var(--accent)}}.note{{background:#fff4da;border-left:4px solid #d4a450;padding:14px}}table{{width:100%;border-collapse:collapse;background:#fff}}th,td{{padding:11px;border-bottom:1px solid var(--line);text-align:left}}th{{color:var(--muted)}}.bar{{position:relative;background:#e2edef;border-radius:4px;height:27px;overflow:hidden}}.bar i{{position:absolute;top:0;bottom:0;background:#92cdd0}}.bar span{{position:relative;padding:0 8px;font-weight:650}}footer{{margin:30px 0;color:var(--muted);font-size:.9rem}}a{{color:var(--accent)}}
</style></head><body><main><header><div class="eyebrow">NeuroAI / v0.6.0</div><h1>Five-state EEG command decoding</h1><p>Personalized four-direction/idle state model · fixed-cadence replay · independent three-channel transfer</p></header>
<h2>BNCI 2a cross-session command results</h2><div class="cards"><article><small>Five-state mean participant BA</small><strong>{pct(f["mean_subject_balanced_accuracy"])}</strong></article><article><small>Idle window command rate</small><strong>{pct(a["idle_command_window_rate"])}</strong></article><article><small>Active issued-command accuracy</small><strong>{pct(a["active_issued_accuracy"])}</strong></article></div>
<p class="note">Idle labels are pre-cue fixation windows, not free-living spontaneous resting state. Transition and artifact-marked windows are excluded from classification scoring, but they remain in the command replay. No cue or class label is given to the inference model.</p>
<table><thead><tr><th>State</th><th>Pooled class recall</th></tr></thead><tbody>{rows}</tbody></table>
<p>{f["n_windows"]:,} quality-valid labeled evaluation windows; no pooling across overlapping windows for a claim of independent trials. T-session model training only; E is historical cross-session evaluation.</p>
<h2>Command gate and idle errors</h2><table><thead><tr><th>Statistic</th><th>Value</th></tr></thead><tbody><tr><td>Continuous windows</td><td>{a["continuous_windows"]:,}</td></tr><tr><td>Pre-cue idle windows</td><td>{a["labeled_idle_windows"]:,}</td></tr><tr><td>Idle candidates before dwell/cooldown</td><td>{a["idle_candidates"]:,} ({pct(a["idle_candidate_rate"])})</td></tr><tr><td>Idle command events after gate</td><td>{a["idle_command_events"]:,} ({pct(a["idle_command_window_rate"])})</td></tr><tr><td>Active commands</td><td>{a["active_command_events"]:,} / {a["labeled_active_windows"]:,} windows</td></tr><tr><td>Commands in unscored transition/artifact windows</td><td>{a["unscored_command_events"]:,} / {a["unscored_transition_or_artifact_windows"]:,} windows</td></tr></tbody></table>
<p>Two consecutive candidates and three-window cooldown. An active score ≥ {m["gate"]["active"]:.2f} and class score ≥ {m["gate"]["intent"]:.2f} are required. Coverage decreases as false triggers are suppressed. Conditional accuracy excludes rejected and unscored windows.</p>
<h2>Independent BNCI 2b transfer</h2><div class="cards"><article><small>Mean participant balanced accuracy</small><strong>{pct(bm["mean_subject_balanced_accuracy"])}</strong></article><article><small>Retained binary imagery trials</small><strong>{bm["n_windows"]:,}</strong></article><article><small>Sessions</small><strong>45</strong></article></div>
<p>Separate three-channel model trained on 2a Session T; 2b never used for training or selection. Source monopolar vs target bipolar montage; this is not external validation of the five-state model.</p>
<footer>Offline research prototype; no medical/device-control claims. <a href="https://www.bbci.de/competition/iv/">BCI Competition IV</a> · <a href="https://bnci-horizon-2020.eu/database/data-sets">BNCI data catalogue</a></footer></main></body></html>'''
    (d/"report.html").write_text(page,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--directory",default="reports/v0.6.0")
    render(p.parse_args().directory)
