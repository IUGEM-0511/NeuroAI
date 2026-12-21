"""Create aggregate-only v1.4 robust classification report."""
import argparse,json
from html import escape
from pathlib import Path

NAMES={"classic50":"Classic equal 50/50 (v1.1)",
       "adaptive25":"Adaptive expert + 25% personal","adaptive50":"Adaptive expert + 50% personal",
       "adaptive75":"Adaptive expert + 75% personal","raw10":"Weighted raw / 10% target",
       "raw25":"Weighted raw / 25% target","transformer":"Source band Transformer",
       "transformer_mix":"Adaptive classic + Transformer","raw_mix":"Adaptive classic + weighted raw",
       "triple":"Triple fusion","selected":"Calibration-selected method"}

def percent(x):
    return "—" if x is None else f"{100*x:.2f}%"

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.4.0" or set(d["methods"])!=set(NAMES):raise ValueError("Expected complete v1.4 metrics.")
    rows="".join(f"<tr><th>{escape(NAMES[k])}</th><td>{percent(m['mean_subject_balanced_accuracy'])}</td><td>{percent(m['pooled_accuracy'])}</td></tr>" for k,m in d["methods"].items())
    sr=d["selected_threshold"];stress=d["synthetic_noise_10uv"]
    curve="".join(f"<tr><th>{escape(t)}</th><td>{percent(m['coverage'])}</td><td>{percent(m['accepted_accuracy'])}</td><td>{percent(m['correct_fraction_all'])}</td><td>{percent(m['accepted_macro_class_accuracy'])}</td></tr>" for t,m in d["fixed_threshold_curve"].items())
    rest="".join(f"<tr><th>{escape(k.replace('_',' '))}</th><td>{r['recordings']}</td><td>{r['model_windows']:,}</td><td>{percent(r['forced_active_fraction_all'])}</td><td>{percent(r['accepted_active_fraction_all'])}</td></tr>" for k,r in d["external_rest_stress"].items())
    class_rows="".join(f"<tr><th>{escape(label)}</th><td>{percent(c)}</td></tr>" for label,c in zip(d["labels"],sr["class_coverage"]))
    gp=Path(metrics_path).with_name("guard_metrics.json")
    guard_section=""
    if gp.exists():
        g=json.loads(gp.read_text())
        gr="".join(f"<tr><th>{escape(k)} µV</th><td>{v['windows']:,}</td><td>{percent(v['quality_coverage_all'])}</td><td>{percent(v['guard_coverage_all'])}</td></tr>" for k,v in g["noise_levels_uv"].items())
        guard_section=f"<h2>Follow-up signal-shift guard (standalone)</h2><p>{escape(g['protocol'])}</p><div class='scroll'><table><thead><tr><th>Added noise SD</th><th>Windows</th><th>Original quality coverage</th><th>Guard coverage</th></tr></thead><tbody>{gr}</tbody></table></div>"
    h=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v1.4 robust transfer</title>
<style>body{{font:16px system-ui,sans-serif;line-height:1.5;margin:0;padding:2rem;background:#fafbfc;color:#142439}}main{{max-width:1130px;margin:auto}}h1{{font-size:clamp(1.8rem,4vw,2.7rem);line-height:1.2}}small{{color:#526780}}.facts{{display:flex;gap:1rem;flex-wrap:wrap}}.facts div{{border:1px solid #bac8d2;border-radius:.65rem;padding:1rem;background:white;flex:1;min-width:11rem}}.facts strong{{display:block;font-size:1.75rem}}table{{width:100%;border-collapse:collapse;background:#fff;text-align:left}}th,td{{padding:.65rem;border-bottom:1px solid #dce4e9}}thead{{font-size:.85rem}}.scroll{{overflow-x:auto}}</style></head><body><main>
<small>NEUROAI / v1.4.0 / RETROSPECTIVE RESEARCH</small><h1>Robust EEG classification and abstention</h1>
<p>Separate forced classification, selective accuracy, and coverage. Scores are not certainty or command outputs.</p>
<div class="facts"><div><strong>{percent(d['methods']['selected']['mean_subject_balanced_accuracy'])}</strong>Selected forced mean participant BA</div><div><strong>{percent(sr['accepted_accuracy'])}</strong>Accepted pooled accuracy</div><div><strong>{percent(sr['coverage'])}</strong>Accepted coverage</div><div><strong>{sr['n']:,}</strong>Clean labeled E windows</div></div>
<h2>Fixed candidates and calibration-only selection</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Mean participant BA</th><th>Pooled accuracy</th></tr></thead><tbody>{rows}</tbody></table></div><p>{escape(d['protocol'])}</p>
<h2>Confidence and coverage</h2><p>Calibration-only threshold: accepted {sr['accepted']:,}/{sr['n']:,}; overall correct-and-accepted fraction {percent(sr['correct_fraction_all'])}. ECE (10 bins) {d['calibration_before']['ece_10_bins']:.4f} before and {d['calibration_after']['ece_10_bins']:.4f} after temperature scaling. Scores after full calibration refit may remain imperfectly calibrated.</p>
<div class="scroll"><table><thead><tr><th>Fixed score threshold</th><th>Coverage</th><th>Accepted accuracy</th><th>Correct / all windows</th><th>Accepted macro class accuracy</th></tr></thead><tbody>{curve}</tbody></table></div>
<h3>Selected threshold coverage by true state</h3><table><tbody>{class_rows}</tbody></table>
<h2>Synthetic additive noise (10 µV)</h2><p>{stress['pre_quality_windows']:,} perturbed windows, {stress['n']:,} passed quality screen. Forced BA {percent(stress['forced_classification']['mean_subject_balanced_accuracy'])}; accepted coverage among quality-valid {percent(stress['coverage'])}; accepted pooled accuracy {percent(stress['accepted_accuracy'])}. Synthetic noise is not a measured emotional or real environmental condition.</p>
<h2>External resting EEG stress (historical PhysioNet)</h2><div class="scroll"><table><thead><tr><th>State</th><th>Recordings</th><th>Model-windows</th><th>Forced active classification / all</th><th>Accepted active classification / all</th></tr></thead><tbody>{rest}</tbody></table></div>
<p>Rest records have no task intent labels. Active classifications here are a proxy for unwanted active predictions, not observed command triggers. Each recording is replayed across nine models; model-windows are not independent people.</p>
{guard_section}<h2>Limits</h2><p>Historical cohorts, overlapping windows, no prospective independent participant validation. No emotion labels or environmental measurement, no headset or physical command test. Existing v1.0 conservative command policy is unchanged. Coverage and accepted accuracy do not guarantee safety.</p><p><a href="metrics.json">Aggregate JSON</a> · No raw EEG or individual profiles</p></main></body></html>"""
    Path(output_path).write_text(h,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v1.4.0")
    a=p.parse_args();root=Path(a.directory);generate(root/"metrics.json",root/"report.html")
if __name__=="__main__":main()
