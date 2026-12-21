"""Aggregate-only v1.6 algorithm comparison HTML report."""
import argparse,json
from pathlib import Path
from html import escape

NAMES={"baseline":"v1.5-style baseline","temporal":"Causal temporal EMA",
       "self_supervised":"Masked paired self-supervision","riemannian":"Multi-band log-Euclidean MDM",
       "personalized":"Personalized transfer","adaptive_filter":"Adaptive spectral filtering",
       "combined":"Combined + temporal","calibration_selected":"T-selected candidate"}

def pct(v,n=2):
    return "—" if v is None else f"{100*v:.{n}f}%"

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.6.0" or set(d["noise"])!={"0","10"}:raise ValueError("Incomplete v1.6 metrics.")
    a=d["noise"]["0"]["methods"];b=d["noise"]["10"]["methods"];r=d["external_rest_test"]
    if set(a)!=set(NAMES) or set(b)!=set(NAMES):raise ValueError("Incomplete candidates.")
    rows=[];pol=[];rest=[]
    for k,name in NAMES.items():
        m0=a[k]["forced"]["mean_subject_balanced_accuracy"];m10=b[k]["forced"]["mean_subject_balanced_accuracy"]
        rows.append(f"<tr><th>{escape(name)}</th><td><div class='track'><i style='width:{100*m0:.2f}%'></i><b>{pct(m0)}</b></div></td><td><div class='track noise'><i style='width:{100*m10:.2f}%'></i><b>{pct(m10)}</b></div></td><td>{100*(m10-m0):+.2f} pp</td></tr>")
        for l,m in (("0",a[k]["joint"]),("10",b[k]["joint"])):
            fields=("coverage_all","accepted_accuracy","correct_fraction_all","idle_active_fraction_quality_valid","correct_active_fraction_quality_valid")
            pol.append(f"<tr><th>{escape(name)}</th><td>{l} µV</td>"+''.join(f"<td>{pct(m[f])}</td>" for f in fields)+"</tr>")
        rest.append(f"<tr><th>{escape(name)}</th>"+''.join(f"<td>{pct(r[eye]['methods'][k]['active_fraction_all'],4)} ({r[eye]['methods'][k]['active']:,})</td><td>{pct(r[eye]['methods'][k]['coverage_all'])}</td>" for eye in ("eyes_open","eyes_closed"))+"</tr>")
    t=d["timings"]
    ts="".join(f"<tr><th>{escape(k.replace('_',' '))}</th><td>{v:.3f}</td></tr>" for k,v in t["score_ms_per_stream_window"].items())
    fs="".join(f"<tr><th>{escape(k.replace('_',' '))}</th><td>{v:.3f}</td></tr>" for k,v in t["mean_fit_seconds"].items())
    cal="".join(f"<tr><th>{escape(NAMES[k])}</th><td>{pct(d['mean_calibration_ba'][k])}</td><td>{d['calibration_choices'].get(k,0)}</td></tr>" for k in NAMES if k!="calibration_selected")
    doc=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v1.6 algorithm comparison</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.55;background:#f6f8fb;color:#17263a;margin:0;padding:2rem}}main{{max-width:1200px;margin:auto}}h1{{font-size:clamp(1.8rem,4vw,2.7rem);line-height:1.12}}small{{color:#546579}}table{{width:100%;border-collapse:collapse;background:white;text-align:left}}th,td{{padding:.6rem;border-bottom:1px solid #dbe3eb}}thead{{font-size:.85rem}}.scroll{{overflow-x:auto}}.track{{background:#e8eff4;position:relative;height:1.5rem;min-width:120px;border-radius:3px;overflow:hidden}}.track i{{height:100%;display:block;background:#6bb7a4}}.track.noise i{{background:#eac07b}}.track b{{position:absolute;left:6px;top:0;font-size:.88rem}}.facts{{display:flex;flex-wrap:wrap;gap:1rem}}.facts div{{flex:1;min-width:10rem;border:1px solid #d1dce6;background:white;padding:1rem;border-radius:.5rem}}.facts strong{{display:block;font-size:1.6rem}}</style></head><body><main><small>NEUROAI / 1.6.0 / ALGORITHM LAB</small><h1>Matched algorithm comparison</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-person task folds</div><div><strong>{d['noise']['0']['original_windows']:,}</strong>Original labeled E windows</div><div><strong>{d['rest_split']['test_recordings']}</strong>Held-out rest recordings</div><div><strong>{len(NAMES)}</strong>Candidate/policy combinations</div></div>
<h2>Forced five-state classification</h2><div class="scroll"><table><thead><tr><th>Method</th><th>0 µV BA</th><th>10 µV BA</th><th>Noise change</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>BA: mean participant balanced accuracy, five-state chance reference 20%. Matched originally valid labeled windows, with re-screening after continuous noise; valid 0/10 µV: {d['noise']['0']['quality_valid']:,}/{d['noise']['10']['quality_valid']:,}. Not directly paired to v1.5 noise samples.</p>
<h2>Joint classification or abstention</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Noise</th><th>Coverage / original</th><th>Accepted accuracy</th><th>Correct / original</th><th>Idle classified as active¹</th><th>Correct active¹</th></tr></thead><tbody>{''.join(pol)}</tbody></table></div>
<p>¹ Among corresponding quality-valid labeled windows. Coverage is not accuracy. Thresholds selected on T OOF and separate validation rest, not E or test rest. No command events.</p>
<h2>External resting EEG</h2><p>Held-out people (20, 40 recordings), replayed across nine models. Model-windows are correlated. No verified moment-to-moment intent.</p><div class="scroll"><table><thead><tr><th>Method</th><th>Eyes open active / all (count)</th><th>Eyes open coverage</th><th>Eyes closed active / all (count)</th><th>Eyes closed coverage</th></tr></thead><tbody>{''.join(rest)}</tbody></table></div>
<h2>Calibration choices</h2><table><thead><tr><th>Method</th><th>Mean T OOF BA</th><th>Selected folds</th></tr></thead><tbody>{cal}</tbody></table><p>Personal mixture weights across folds: {escape(str(d['personal_weights']))}</p>
<h2>CPU timings</h2><p>Parallel wall-clock benchmark: {t['total_benchmark_wall_seconds']:.1f} s. Scored {t['scored_stream_windows']:,} full-stream valid E windows across conditions. Shared feature extraction times are separate. These are not end-to-end BCI latency measurements.</p><div class="scroll"><table><thead><tr><th>Score or feature stage</th><th>ms / valid stream window</th></tr></thead><tbody>{ts}</tbody></table></div><div class="scroll"><table><thead><tr><th>Fit stage</th><th>Mean fold seconds</th></tr></thead><tbody>{fs}</tbody></table></div>
<h2>Limitations</h2><p>Historical data, synthetic continuous white noise, correlated windows, possible cross-dataset hardware confounds; no prospective new cohort, emotion, physical device, actual command or clinical validation. Causal EMA may delay response. Masked paired reconstruction is linear self-supervision, not a deep foundation model. Existing conservative virtual-command path is unchanged.</p><p><a href="metrics.json">Aggregate JSON</a> · <a href="README.md">Protocol</a></p></main></body></html>"""
    Path(output_path).write_text(doc,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v1.6.0")
    a=p.parse_args();r=Path(a.directory);generate(r/"metrics.json",r/"report.html")

if __name__=="__main__":main()
