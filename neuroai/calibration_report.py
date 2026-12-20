"""Self-contained aggregate v0.5 report (no recorded signals or personal profiles)."""
import argparse
from pathlib import Path
import json
import html


K="mean_subject_balanced_accuracy"


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def render(directory):
    d=Path(directory)
    m=json.loads((d/"metrics.json").read_text())
    r=json.loads((d/"replay_metrics.json").read_text())
    full=m["budgets"]["full"];base=m["zero_shot"]
    gain=(full["metrics"][K]-base[K])*100
    if "paired_bootstrap_interval" in m:
        intervals=m["paired_bootstrap_interval"]
    else:
        from .aggregate_release import public_calibration
        intervals=public_calibration(m)["paired_bootstrap_interval"]
    rows=[("Zero-shot (v0.4)",0,base)]+[(k.replace("_"," "),v["calibration_trials"],v["metrics"]) for k,v in m["budgets"].items()]
    model_rows="".join(f'<tr><td>{html.escape(n)}</td><td>{c:,}</td><td><div class="bar"><i style="width:{v[K]:.2%}"></i><span>{pct(v[K])}</span></div></td><td>{pct(v["pooled_accuracy"])}</td></tr>' for n,c,v in rows)
    selective="".join(f'<tr><td>{x["threshold"]:.0%}</td><td>{x["accepted"]}</td><td>{pct(x["coverage"])}</td><td>{pct(x["accuracy"])}</td></tr>' for x in full["selective"])
    replay_rows="".join(f'<tr><td>{k} s</td><td>{x["metrics"]["n_trials"]:,}</td><td>{x["rejected"]:,}</td><td>{pct(x["metrics"][K])}</td></tr>' for k,x in r["windows"].items())
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v0.5.0 — Calibration benchmark</title>
<style>
:root{{--ink:#162c3b;--muted:#526779;--line:#dce7ed;--teal:#136f79}}*{{box-sizing:border-box}}body{{font:16px/1.6 system-ui,sans-serif;background:#f5f8fa;color:var(--ink);margin:0}}main{{max-width:1050px;margin:auto;padding:32px 18px}}header{{padding:16px 0 26px;border-bottom:1px solid var(--line)}}h1{{font-size:2.35rem;line-height:1.15;margin:8px 0}}h2{{font-size:1.35rem;margin:30px 0 12px}}p{{color:var(--muted)}}.eyebrow{{font-size:.85rem;font-weight:700;color:var(--teal)}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px}}article{{background:white;border:1px solid var(--line);border-radius:8px;padding:18px}}small{{display:block;color:var(--muted)}}strong{{display:block;font-size:1.75rem;color:var(--teal);margin:5px 0}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:11px;text-align:left;border-bottom:1px solid var(--line)}}th{{font-size:.9rem;color:var(--muted)}}.bar{{position:relative;height:27px;min-width:100px;background:#e5eff1;border-radius:4px;overflow:hidden}}.bar i{{position:absolute;background:#88c9c9;top:0;bottom:0}}.bar span{{position:relative;display:block;padding:0 8px;font-weight:650}}.note{{background:#fff5de;border-left:4px solid #d5a245;padding:14px}}.scroll{{overflow-x:auto}}footer{{margin:30px 0;font-size:.9rem;color:var(--muted)}}a{{color:var(--teal)}}
</style></head><body><main><header><div class="eyebrow">NeuroAI / v0.5.0</div><h1>Personalized EEG &amp; continuous replay</h1><p>BNCI 2014-001 · Left/right motor imagery · CPU-only · Session T → Session E</p></header>
<h2>Cross-session accuracy</h2><div class="cards"><article><small>Full labeled calibration: mean participant BA</small><strong>{pct(full["metrics"][K])}</strong></article><article><small>Zero-shot baseline</small><strong>{pct(base[K])}</strong></article><article><small>Change on matched evaluation</small><strong>{gain:+.2f} pp</strong></article></div>
<p class="note">Session E was scored zero-shot in v0.4, so this is historical regression rather than a fresh blind dataset. All new calibration and candidate selection use Session T alone; E signals and labels are not used to fit or select a model. This result is participant-specific, not generalization to new uncalibrated people.</p>
<div class="scroll"><table><thead><tr><th>Calibration budget</th><th>Total labeled T trials</th><th>Mean participant BA</th><th>Pooled accuracy</th></tr></thead><tbody>{model_rows}</tbody></table></div>
<p>Paired descriptive 95% participant bootstrap interval for full calibration gain: [{intervals[0]*100:+.2f}, {intervals[1]*100:+.2f}] pp (9 participants, not a confirmatory significance test). Binary chance balanced accuracy is 50%.</p>
<h2>Confidence gate — full calibration</h2><div class="scroll"><table><thead><tr><th>Output score threshold</th><th>Accepted</th><th>Coverage</th><th>Accepted pooled accuracy</th></tr></thead><tbody>{selective}</tbody></table></div>
<p>Higher thresholds abstain more frequently. The accepted accuracy is conditional on coverage and is not overall accuracy. Scores are not validated probability calibration.</p>
<h2>Continuous recorded replay</h2><div class="scroll"><table><thead><tr><th>Endpoint (trial onset)</th><th>Valid windows</th><th>Rejected</th><th>Mean participant BA</th></tr></thead><tbody>{replay_rows}</tbody></table></div>
<p>Trailing 3-second windows at 250 Hz; no sample beyond each endpoint is processed. Median single-window CPU computation: {r["single_window_cpu_ms"]["median"]:.2f} ms; p95 {r["single_window_cpu_ms"]["p95"]:.2f} ms (small local timing sample, excludes 3 s acquisition and disk loading). Offline known-cue replay, not live BCI; idle false positives and hardware are not tested.</p>
<p>Participant-level measurements, fitted profiles and recording traces remain local. Only group-level aggregates are included in this public report.</p>
<footer>Research prototype only · Full protocol and metrics in repository · <a href="https://doi.org/10.1109/TBME.2011.2172210">Covariance-based BCI reference</a> · <a href="https://www.bbci.de/competition/iv/desc_2a.pdf">BNCI task protocol</a></footer></main></body></html>'''
    (d/"report.html").write_text(page,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--directory",default="reports/v0.5.0")
    render(p.parse_args().directory)
