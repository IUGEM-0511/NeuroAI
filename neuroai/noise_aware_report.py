"""Aggregate-only v1.5 noise-aware and joint-abstention report."""
import argparse,json
from html import escape
from pathlib import Path

NAMES={"confidence_only":"Confidence only","confidence_guard":"Confidence + signal guard",
       "mi_only_joint":"Confidence + guard + task-only activity gate",
       "rest_aware_joint":"Confidence + guard + rest-aware activity gate"}

def pct(v):return "—" if v is None else f"{100*v:.2f}%"

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.5.0" or set(d["noise"])!={"0","5","10","15"}:raise ValueError("Expected complete v1.5 metrics.")
    forced="".join(f"<tr><th>{escape(k)} µV</th><td>{r['quality_valid']:,}/{r['original_windows']:,}</td><td>{pct(r['clean_trained']['mean_subject_balanced_accuracy'])}</td><td>{pct(r['noise_augmented']['mean_subject_balanced_accuracy'])}</td></tr>" for k,r in d["noise"].items())
    policy=[]
    for noise,r in d["noise"].items():
        if set(r["policies"])!=set(NAMES):raise ValueError("Incomplete policy data.")
        for key,m in r["policies"].items():
            policy.append(f"<tr><th>{escape(noise)} µV</th><td>{escape(NAMES[key])}</td><td>{pct(m['coverage_all'])}</td><td>{pct(m['accepted_accuracy'])}</td><td>{pct(m['correct_fraction_all'])}</td><td>{pct(m['idle_active_fraction_quality_valid'])}</td><td>{pct(m['correct_active_fraction_quality_valid'])}</td></tr>")
    rest=[]
    for state,r in d["external_rest_test"].items():
        for key in NAMES:
            m=r[key];rest.append(f"<tr><th>{escape(state.replace('_',' '))}</th><td>{escape(NAMES[key])}</td><td>{r['windows']:,}</td><td>{pct(m['coverage_all'])}</td><td>{100*m['active_fraction_all']:.4f}% ({m['active']:,})</td></tr>")
    clean=d["noise"]["0"];noisy=d["noise"]["10"];joint=noisy["policies"]["rest_aware_joint"]
    h=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v1.5 noise-aware transfer</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;margin:0;padding:2rem;background:#f8fafc;color:#142439}}main{{max-width:1220px;margin:auto}}h1{{font-size:clamp(1.8rem,4vw,2.8rem);line-height:1.15}}small{{color:#53677c}}.facts{{display:flex;gap:1rem;flex-wrap:wrap}}.facts div{{border:1px solid #b8c6d3;border-radius:.65rem;padding:1rem;background:white;flex:1;min-width:11rem}}.facts strong{{display:block;font-size:1.75rem}}table{{width:100%;border-collapse:collapse;background:white;text-align:left}}th,td{{padding:.6rem;border-bottom:1px solid #dce4e9}}thead{{font-size:.8rem}}.scroll{{overflow-x:auto}}</style></head><body><main>
<small>NEUROAI / v1.5.0 / RETROSPECTIVE RESEARCH</small><h1>Noise-aware classification and background rejection</h1>
<p>Paired clean/augmented training and joint confidence, raw signal and task-activity checks. No commands.</p>
<div class="facts"><div><strong>{pct(noisy['clean_trained']['mean_subject_balanced_accuracy'])} → {pct(noisy['noise_augmented']['mean_subject_balanced_accuracy'])}</strong>10 µV forced BA</div><div><strong>{pct(joint['coverage_all'])}</strong>10 µV joint coverage</div><div><strong>{pct(joint['accepted_accuracy'])}</strong>10 µV joint accepted accuracy</div><div><strong>{clean['original_windows']:,}</strong>Matched original E windows</div></div>
<h2>Forced five-state classification</h2><div class="scroll"><table><thead><tr><th>Added noise SD</th><th>Quality-valid / original</th><th>Clean-trained BA</th><th>Noise-augmented BA</th></tr></thead><tbody>{forced}</tbody></table></div><p>{escape(d['protocol'])}</p>
<h2>Joint evaluation — task recordings</h2><div class="scroll"><table><thead><tr><th>Noise</th><th>Policy</th><th>Coverage / original</th><th>Accepted accuracy</th><th>Correct / original</th><th>Idle classified as active¹</th><th>Correct active¹</th></tr></thead><tbody>{''.join(policy)}</tbody></table></div><p>¹ Fractions among corresponding quality-valid labeled idle or active task windows. These are window classification metrics, not command events.</p>
<h2>External resting EEG — disjoint test group</h2><p>20 rest-training people, 10 rest-validation people, 20 rest-test people; {d['rest_split']['test_recordings']} held-out recordings. Historical data, no verified moment-to-moment intent labels. Replayed across nine target models, not independent subjects for each model-window.</p>
<div class="scroll"><table><thead><tr><th>Rest state</th><th>Policy</th><th>Model-windows</th><th>Coverage</th><th>Active classifications / all</th></tr></thead><tbody>{''.join(rest)}</tbody></table></div>
<h2>Limitations</h2><p>Synthetic white noise is not measured emotion, movement artifact, or real environmental noise. External rest may differ in hardware/montage/session; background scores may learn dataset differences. Clean and noisy windows overlap and are correlated. No blind new cohort, physical headset, command-trigger, or clinical validation. Gate thresholds selected on calibration can shift on E. Accepted scores are not safety guarantees; existing conservative virtual-command path is unchanged.</p>
<p><a href="metrics.json">Aggregate JSON</a> · No raw EEG or individual profiles</p></main></body></html>"""
    Path(output_path).write_text(h,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v1.5.0")
    a=p.parse_args();root=Path(a.directory);generate(root/"metrics.json",root/"report.html")
if __name__=="__main__":main()
