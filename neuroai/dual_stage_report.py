"""Offline v1.8 aggregate report; no individual EEG or fitted profiles."""
import argparse,json
from pathlib import Path
from html import escape

NAMES={"v16_combined":"v1.6 combined (historical)",
       "v17_personal_fixed":"v1.7 personalized fixed (historical)",
       "v17_personal_adaptive":"v1.7 personalized adaptive (historical)",
       "dual_single":"v1.8 dual single",
       "dual_matched_dwell":"v1.8 matched 2-window confirmation",
       "dual_calibrated_dwell":"v1.8 calibrated confirmation"}

def pct(v,n=2):return "—" if v is None else f"{100*v:.{n}f}%"

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.8.0" or set(d["noise"])!={"0","10"}:raise ValueError("Incomplete v1.8 metrics.")
    z=d["noise"]["0"]["methods"];n=d["noise"]["10"]["methods"];rest=d["external_rest_test"]
    if set(z)!=set(NAMES) or set(n)!=set(NAMES):raise ValueError("Incomplete method data.")
    rows=[];joint=[];rr=[]
    for k,name in NAMES.items():
        a=z[k]["forced"]["mean_subject_balanced_accuracy"];b=n[k]["forced"]["mean_subject_balanced_accuracy"]
        rows.append(f"<tr><th>{escape(name)}</th><td><div class='bar'><i style='width:{100*a:.2f}%'></i><b>{pct(a)}</b></div></td><td><div class='bar noisy'><i style='width:{100*b:.2f}%'></i><b>{pct(b)}</b></div></td></tr>")
        for level,m in (("0",z[k]["joint"]),("10",n[k]["joint"])):
            cols=("coverage_all","accepted_accuracy","correct_fraction_all","idle_active_fraction_quality_valid","correct_active_fraction_quality_valid")
            joint.append(f"<tr><th>{escape(name)}</th><td>{level} µV</td>"+''.join(f"<td>{pct(m[v])}</td>" for v in cols)+"</tr>")
        parts=[]
        for e in ("eyes_open","eyes_closed"):
            m=rest[e]["methods"][k];bouts=m.get("active_bouts")
            parts.append(f"<td>{pct(m['active_fraction_all'],4)} ({m['active']:,})</td><td>{'—' if bouts is None else f'{bouts:,}'}</td>")
        rr.append(f"<tr><th>{escape(name)}</th>{''.join(parts)}</tr>")
    stages=[]
    for k,m in d["noise"].items():
        s=m["stages"];stages.append(f"<tr><th>{k} µV</th><td>{s['activity_roc_auc_pooled']:.3f}</td><td>{pct(s['activity_mean_subject_ba'])}</td><td>{pct(s['activity_idle_positive'])}</td><td>{pct(s['activity_active_positive'])}</td><td>{pct(s['motor_mean_subject_ba'])}</td></tr>")
    a=d["architecture"];t=d["timings"];c=d["control"];p=d["policies"]
    h=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v1.8 dual-stage temporal decoder</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;background:#f6f8fb;color:#172c3e;margin:0;padding:2rem}}main{{max-width:1200px;margin:auto}}h1{{font-size:clamp(1.8rem,4vw,2.8rem);line-height:1.1}}small{{color:#566b7e}}.facts{{display:flex;gap:1rem;flex-wrap:wrap}}.facts div{{flex:1;min-width:10rem;padding:1rem;border:1px solid #cfdae5;background:white;border-radius:.55rem}}.facts strong{{display:block;font-size:1.6rem}}table{{width:100%;border-collapse:collapse;background:white;text-align:left}}th,td{{border-bottom:1px solid #dce5ec;padding:.6rem}}thead{{font-size:.85rem}}.scroll{{overflow-x:auto}}.bar{{position:relative;min-width:100px;height:1.5rem;background:#e8eff4;border-radius:4px;overflow:hidden}}.bar i{{display:block;height:100%;background:#67b6a3}}.bar.noisy i{{background:#eab86b}}.bar b{{position:absolute;left:6px;top:0;font-size:.9rem}}</style></head><body><main>
<small>NEUROAI / v1.8.0 / DUAL-STAGE TEMPORAL RESEARCH</small><h1>Independent activity proxy and active-only motor decoder</h1><p>{escape(d['protocol'])}</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-person folds</div><div><strong>{a['context']}</strong>Completed-window context</div><div><strong>{d['noise']['0']['original_windows']:,}</strong>Matched labeled E windows</div><div><strong>{d['rest_split']['test_recordings']}</strong>Held-out rest recordings</div></div>
<h2>Independent stage diagnostics</h2><div class="scroll"><table><thead><tr><th>Noise</th><th>Binary activity AUC (pooled)</th><th>Binary activity BA</th><th>Idle positive at 0.5</th><th>Active positive at 0.5</th><th>Four-class motor BA on active</th></tr></thead><tbody>{''.join(stages)}</tbody></table></div><p>BA is mean participant balanced accuracy. Binary chance 50%, four-class chance reference 25%. Activity is a cue-defined task proxy, not verified intention.</p>
<h2>Five-state forced classification</h2><div class="scroll"><table><thead><tr><th>Method</th><th>0 µV BA</th><th>10 µV BA</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div><p>All v1.8 policies share the same forced classifier. Five-state chance reference 20%.</p>
<h2>Joint decisions (classification or abstention)</h2><p>Calibration budgets: worst supported idle group {pct(d['budgets']['idle'])}, rest group {pct(d['budgets']['rest'])}. Budgets do not guarantee E performance. Matched dwell uses identical single-window thresholds; calibrated dwell independently selects thresholds and two/three consecutive windows.</p><div class="scroll"><table><thead><tr><th>Method</th><th>Noise</th><th>Coverage</th><th>Accepted accuracy</th><th>Correct / original</th><th>Idle as active¹</th><th>Correct active¹</th></tr></thead><tbody>{''.join(joint)}</tbody></table></div><p>¹ Among corresponding valid labeled windows; coverage and correct / original use all original windows. These are not command events.</p>
<h2>External resting EEG</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Open active / all (count)</th><th>Open bouts</th><th>Closed active / all (count)</th><th>Closed bouts</th></tr></thead><tbody>{''.join(rr)}</tbody></table></div><p>Replayed across nine models, without verified moment-to-moment intent. Bouts count contiguous accepted same-class positive window runs; not commands. Historical bouts not available.</p>
<h2>Calibration and computation</h2><p>Personal weight fold counts: {escape(str(d['personal_weights']))}. Policy summary: {escape(str(p))}. {t['scored_stream_windows']:,} valid full-stream scoring passes; {t['score_ms_per_stream_window']:.3f} ms/window shared CPU scoring wall time (features and all new candidates), not device latency. Complete run: {t['benchmark_wall_seconds']:.1f} seconds.</p>
<h2>Experimental boundaries</h2><p>Historical control source commit <code>{escape(c['source_commit'])}</code>, not refit. Same historical E protocol and matched counts, no independent prospective cohort or paired sample-level significance analysis. Synthetic white noise does not represent measured real-world artifacts or emotions. Rest may reflect montage/device differences. No physical device, command trigger or clinical validation; prior virtual command pipeline unchanged.</p><p><a href="metrics.json">Aggregate JSON</a> · <a href="README.md">Protocol</a></p></main></body></html>"""
    Path(output_path).write_text(h,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v1.8.0")
    a=p.parse_args();r=Path(a.directory);generate(r/"metrics.json",r/"report.html")

if __name__=="__main__":main()
