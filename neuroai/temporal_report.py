"""Offline aggregate report for v1.7, no EEG or participant profiles."""
import argparse,json
from pathlib import Path
from html import escape

NAMES={"v16_combined":"v1.6 combined (frozen historical control)",
       "source_transformer":"Source causal Transformer",
       "pooled_temporal":"Pooled temporal transfer",
       "personal_fixed":"Personalized Transformer + fixed rejection",
       "personal_adaptive":"Personalized Transformer + adaptive rejection"}

def pct(v,n=2):return "—" if v is None else f"{100*v:.{n}f}%"

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.7.0" or set(d["noise"])!={"0","10"}:raise ValueError("Incomplete v1.7 metrics.")
    z=d["noise"]["0"]["methods"];n=d["noise"]["10"]["methods"];rest=d["external_rest_test"]
    if set(z)!=set(NAMES) or set(n)!=set(NAMES):raise ValueError("Incomplete method data.")
    rows=[];joint=[];rr=[]
    for k,name in NAMES.items():
        a=z[k]["forced"]["mean_subject_balanced_accuracy"];b=n[k]["forced"]["mean_subject_balanced_accuracy"]
        rows.append(f"<tr><th>{escape(name)}</th><td><div class='bar'><i style='width:{100*a:.2f}%'></i><b>{pct(a)}</b></div></td><td><div class='bar noisy'><i style='width:{100*b:.2f}%'></i><b>{pct(b)}</b></div></td></tr>")
        for level,m in (("0",z[k]["joint"]),("10",n[k]["joint"])):
            cols=("coverage_all","accepted_accuracy","correct_fraction_all","idle_active_fraction_quality_valid","correct_active_fraction_quality_valid")
            joint.append(f"<tr><th>{escape(name)}</th><td>{level} µV</td>"+''.join(f"<td>{pct(m[v])}</td>" for v in cols)+"</tr>")
        rr.append(f"<tr><th>{escape(name)}</th>"+''.join(f"<td>{pct(rest[e]['methods'][k]['active_fraction_all'],4)} ({rest[e]['methods'][k]['active']:,})</td><td>{pct(rest[e]['methods'][k]['coverage_all'])}</td>" for e in ("eyes_open","eyes_closed"))+"</tr>")
    a=d["architecture"];t=d["timings"];c=d["control"]
    h=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v1.7 temporal Transformer</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;background:#f6f8fb;color:#172c3e;margin:0;padding:2rem}}main{{max-width:1200px;margin:auto}}h1{{font-size:clamp(1.8rem,4vw,2.8rem);line-height:1.1}}small{{color:#566b7e}}.facts{{display:flex;gap:1rem;flex-wrap:wrap}}.facts div{{flex:1;min-width:10rem;padding:1rem;border:1px solid #cfdae5;background:white;border-radius:.55rem}}.facts strong{{display:block;font-size:1.6rem}}table{{width:100%;border-collapse:collapse;background:white;text-align:left}}th,td{{border-bottom:1px solid #dce5ec;padding:.6rem}}thead{{font-size:.85rem}}.scroll{{overflow-x:auto}}.bar{{position:relative;min-width:100px;height:1.5rem;background:#e8eff4;border-radius:4px;overflow:hidden}}.bar i{{display:block;height:100%;background:#67b6a3}}.bar.noisy i{{background:#eab86b}}.bar b{{position:absolute;left:6px;top:0;font-size:.9rem}}</style></head><body><main>
<small>NEUROAI / v1.7.0 / CAUSAL RESEARCH</small><h1>Personalized temporal Transformer</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{a['context']}</strong>Completed-window context</div><div><strong>{a['layers']} × {a['heads']}</strong>Attention layers × heads</div><div><strong>{d['noise']['0']['original_windows']:,}</strong>Matched labeled E windows</div><div><strong>{d['rest_split']['test_recordings']}</strong>Held-out rest recordings</div></div>
<h2>Five-state forced classification</h2><p>Mean participant balanced accuracy; 20% five-state chance reference. Personalized fixed/adaptive policies share exactly the same forced classifier.</p><div class="scroll"><table><thead><tr><th>Method</th><th>0 µV BA</th><th>10 µV BA</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>Joint decisions (classification or abstention)</h2><p><strong>Practical limitation:</strong> at 10 µV, the personalized adaptive policy correctly accepts {pct(n['personal_adaptive']['joint']['correct_active_fraction_quality_valid'])} of quality-valid active windows versus {pct(n['personal_fixed']['joint']['correct_active_fraction_quality_valid'])} with the same fixed classifier, but its idle-as-active fraction is {pct(n['personal_adaptive']['joint']['idle_active_fraction_quality_valid'])}. The calibration idle target does not reliably transfer to E. Do not treat this as a deployable command policy.</p><div class="scroll"><table><thead><tr><th>Method</th><th>Noise</th><th>Coverage</th><th>Accepted accuracy</th><th>Correct / original</th><th>Idle as active¹</th><th>Correct active¹</th></tr></thead><tbody>{''.join(joint)}</tbody></table></div><p>¹ Among corresponding valid labeled windows; coverage and correct / original are over all original windows. These are NOT command events.</p>
<h2>External resting EEG</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Open active / all (count)</th><th>Open coverage</th><th>Closed active / all (count)</th><th>Closed coverage</th></tr></thead><tbody>{''.join(rr)}</tbody></table></div><p>Replayed across nine models, no verified moment-to-moment intent. Rest rates are classification proxies.</p>
<h2>Calibration and computation</h2><p>Personal mixture fold counts: {escape(str(d['personal_weights']))}. Normal/shift-enabled fold counts: {escape(str(d['adaptive_enabled_folds']))}. Stratum counts in labeled test: clean {escape(str(d['noise']['0']['strata_counts']))}; 10 µV {escape(str(d['noise']['10']['strata_counts']))} (-1 gross, 0 normal, 1 shifted). {t['scored_stream_windows']:,} valid full-stream scoring passes; {t['score_ms_per_stream_window']:.3f} ms/window shared CPU scoring wall time, including features and all new candidates, not end-to-end latency. Total benchmark {t['benchmark_wall_seconds']:.1f} seconds.</p>
<h2>Experimental boundaries</h2><p>Frozen control source commit <code>{escape(c['source_commit'])}</code>; not refit. Same historical E protocol and matched counts, different training augmentation, no independent prospective cohort or paired sample-level significance analysis. Synthetic white noise does not represent measured real-world artifacts or emotions. Rest may reflect montage and device differences. No physical device, command trigger or clinical validation; prior virtual command pipeline remains unchanged.</p><p><a href="metrics.json">Aggregate JSON</a> · <a href="README.md">Protocol</a></p></main></body></html>"""
    Path(output_path).write_text(h,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v1.7.0")
    a=p.parse_args();r=Path(a.directory);generate(r/"metrics.json",r/"report.html")

if __name__=="__main__":main()
