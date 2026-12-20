"""Render the v0.4 numerical benchmark as an offline, dependency-free report."""
import argparse
import html
import json
from pathlib import Path

import numpy as np

METRIC="mean_subject_balanced_accuracy"


def percent(x):return f"{x:.2%}"


def paired_interval(new,old):
    """Descriptive paired participant bootstrap; not independent confirmatory evidence."""
    a={v["subject"]:v["balanced_accuracy"] for v in new["per_subject"]}
    b={v["subject"]:v["balanced_accuracy"] for v in old["per_subject"]}
    diff=np.array([a[s]-b[s] for s in sorted(a.keys()&b.keys())])
    rng=np.random.default_rng(42)
    boot=rng.choice(diff,(10000,len(diff)),replace=True).mean(1)
    return tuple(np.quantile(boot,[.025,.975]))


def render(directory):
    directory=Path(directory)
    d=json.loads((directory/"metrics.json").read_text())
    e=json.loads((directory/"external_metrics.json").read_text()) if (directory/"external_metrics.json").exists() else None
    old=d["individual_regression"]["eegnet_8x2"]
    val=d["selected_validation"];test=d["selected_regression"]
    lo,hi=paired_interval(test,old)
    rows=[]
    for name,c in d["candidates"].items():
        rows.append((name,c["metrics"][METRIC],d["individual_regression"][name][METRIC]))
    rows.append(("Validation-selected fusion",val[METRIC],test[METRIC]))
    trs="".join(f'<tr><td>{html.escape(n)}</td><td>{percent(v)}</td><td><div class="bar"><i style="width:{t:.2%}"></i><span>{percent(t)}</span></div></td></tr>' for n,v,t in rows)
    weights=", ".join(f"{n}: {w:.0%}" for n,w in d["selected_weights"].items() if w)
    diff=(test[METRIC]-old[METRIC])*100
    external_html="<p>Independent external evaluation not completed.</p>"
    if e:
        m=e["target_all"];t=e["target_sessions"]
        external_html=f'<p>A separately trained 17-channel FBCNet-inspired model was frozen before target evaluation. All 9 people and both BNCI sessions were evaluated, using only hand imagery and excluding session-marked artifacts and fixed signal-quality failures.</p><div class="cards"><article><small>External mean participant BA</small><strong>{percent(m[METRIC])}</strong></article><article><small>Retained trials / annotated hand trials</small><strong>{m["n_trials"]:,} / 2,592</strong></article><article><small>Session T / E mean BA</small><strong>{percent(t["T"][METRIC])} / {percent(t["E"][METRIC])}</strong></article></div><p>{html.escape(e["caveat"])}</p>'
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v0.4.0 — EEG benchmark</title>
<style>
:root{{color-scheme:light;--ink:#11283a;--muted:#526779;--blue:#197f91;--line:#dbe6eb}}*{{box-sizing:border-box}}body{{font:16px/1.6 system-ui,sans-serif;margin:0;background:#f3f7f9;color:var(--ink)}}main{{max-width:1000px;margin:auto;padding:36px 20px}}header{{border-bottom:1px solid var(--line);padding-bottom:22px}}h1{{font-size:2.45rem;line-height:1.1;margin:10px 0}}h2{{font-size:1.4rem;margin:35px 0 15px}}p{{color:var(--muted)}}.eyebrow{{color:var(--blue);font-weight:700;letter-spacing:.08em;font-size:.85rem}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}}article{{padding:18px;background:white;border:1px solid var(--line);border-radius:8px}}small{{display:block;color:var(--muted)}}strong{{display:block;font-size:1.65rem;margin-top:6px}}table{{width:100%;border-collapse:collapse;background:white}}th,td{{padding:13px;text-align:left;border-bottom:1px solid var(--line)}}th{{font-size:.9rem;color:var(--muted)}}.bar{{position:relative;min-width:100px;background:#ebf2f4;height:28px;border-radius:3px;overflow:hidden}}.bar i{{position:absolute;top:0;bottom:0;background:#8ec9ce}}.bar span{{position:relative;display:block;padding:1px 6px;font-weight:700;font-variant-numeric:tabular-nums}}.note{{padding:16px;background:#fff5d9;border-left:4px solid #d6a23c}}footer{{margin:32px 0;color:var(--muted);font-size:.9rem}}a{{color:#117487}}
</style></head><body><main><header><div class="eyebrow">NeuroAI / v0.4.0</div><h1>Multi-model EEG decoding</h1><p>Left versus right motor imagery • real human EEG • 109 participants • CPU-only</p></header>
<h2>PhysioNet EEGMMIDB</h2><div class="cards"><article><small>Validation-selected mean BA</small><strong>{percent(val[METRIC])}</strong></article><article><small>Historical regression mean BA</small><strong>{percent(test[METRIC])}</strong></article><article><small>Change from v0.3 (percentage points)</small><strong>{diff:+.2f} pp</strong></article></div>
<p class="note">The regression participants (95–109) were previously evaluated in v0.3. This is a comparison against an already reported benchmark, not a fresh blind test. Validation people alone determine checkpoint and fusion selection.</p>
<h2>Architecture comparison</h2><table><thead><tr><th>Model</th><th>Validation BA</th><th>Regression BA</th></tr></thead><tbody>{trs}</tbody></table>
<p>Selected weights: {html.escape(weights)}. Equal-participant mean balanced accuracy, 50% binary chance reference. Descriptive paired participant bootstrap interval for change: {lo*100:+.2f} to {hi*100:+.2f} pp (95%, not confirmatory).</p>
<h2>Independent external dataset</h2>{external_html}
<h2>Reproduce</h2><p>Run <code>python -m neuroai.ensemble_benchmark</code> and <code>python -m neuroai.external_benchmark</code> with the pinned v0.3 EEG dependencies. All recordings remain local. See README and machine-readable result files for the full protocol.</p>
<footer>Research prototype only. Offline cued motor imagery; not a general thought reader or medical device. <a href="https://arxiv.org/abs/2104.01233">FBCNet</a> · <a href="https://doi.org/10.1002/hbm.23730">Shallow ConvNet</a> · <a href="https://doi.org/10.3389/fnins.2012.00055">BNCI dataset</a>.</footer></main></body></html>'''
    (directory/"report.html").write_text(page)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--directory",default="reports/v0.4.0")
    render(p.parse_args().directory)
