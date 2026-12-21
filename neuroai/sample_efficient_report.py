"""Create a local aggregate-only v1.3 calibration-budget report."""
import argparse,json
from html import escape
from pathlib import Path

NAMES={"classical":"Traditional baseline","weighted_raw":"Weighted raw descriptors",
       "weighted_ssl":"Weighted + masked encoder","classical_ssl_fusion":"Traditional + SSL fusion"}
BINARY_NAMES={"a_only":"2a T source","a_plus_other_b":"2a T + other 2b T",
              "a_plus_other_b_four_per_class":"Joint source + 4 labeled trials/hand"}
BUDGET_NAMES={"0":"Unlabeled reference","2":"2 trials per imagery class",
              "4":"4 trials per imagery class","full":"Full first run"}

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.3.0" or set(d["budgets"])!=set(BUDGET_NAMES):raise ValueError("Expected v1.3 budgets.")
    def bar(v):
        v=100*v
        if not 0<=v<=100:raise ValueError("Invalid balanced accuracy.")
        return f"<div class='bar'><span style='width:{v:.4f}%'></span><b>{v:.2f}%</b></div>"
    rr=[]
    for k,v in d["budgets"].items():
        if set(v["methods"])!=set(NAMES):raise ValueError("Incomplete methods.")
        cells="".join(f"<td>{bar(m['mean_subject_balanced_accuracy'])}</td>" for m in v["methods"].values())
        rr.append(f"<tr><th>{escape(BUDGET_NAMES[k])}</th><td>{v['labeled_trials_total']:,}</td><td>{v['labeled_windows_total']:,}</td>{cells}</tr>")
    b=d["binary_joint"]
    bb="".join(f"<tr><th>{escape(BINARY_NAMES[k])}</th><td>{bar(m['mean_subject_balanced_accuracy'])}</td><td>{100*m['pooled_accuracy']:.2f}%</td></tr>" for k,m in b["methods"].items())
    headings="".join(f"<th>{escape(n)}</th>" for n in NAMES.values())
    n=d["budgets"]["0"]["methods"]["classical"]["n_windows"]
    h=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v1.3 sample-efficient transfer</title>
<style>body{{font:16px system-ui,sans-serif;margin:0;padding:2rem;line-height:1.5;color:#17243a;background:#f8f9fb}}main{{max-width:1200px;margin:auto}}h1{{font-size:clamp(1.8rem,4vw,2.7rem);line-height:1.2}}small{{color:#51657f}}.facts{{display:flex;gap:1rem;flex-wrap:wrap}}.facts div{{border:1px solid #b6c0cc;border-radius:.65rem;padding:1rem;flex:1;min-width:10rem;background:#fff}}.facts strong{{display:block;font-size:1.7rem}}table{{width:100%;border-collapse:collapse;text-align:left;background:#fff}}th,td{{padding:.65rem;border-bottom:1px solid #d9e1e8;white-space:nowrap}}thead{{font-size:.8rem}}.bar{{position:relative;min-width:100px;padding:.35rem;background:#e8edf2;border-radius:.3rem;overflow:hidden}}.bar span{{position:absolute;inset:0 auto 0 0;background:#42b4a9a0}}.bar b{{position:relative}}.scroll{{overflow-x:auto}}</style></head><body><main>
<small>NEUROAI / v1.3.0 / RESEARCH BENCHMARK</small><h1>How many labeled trials are needed?</h1>
<p>Mean participant balanced accuracy across identical held-out five-state E windows. Every method uses a target first-run reference; 0 means no target labels, not zero target EEG.</p>
<div class="facts"><div><strong>{d['participants']}</strong>Held-out participants</div><div><strong>{n:,}</strong>Matched valid E windows</div><div><strong>{d['total_target_reference_quality_valid_windows']:,}</strong>Unlabeled target reference windows across folds</div></div>
<h2>BNCI 2a · Calibration budgets</h2><div class="scroll"><table><thead><tr><th>Target calibration</th><th>Trials (total)</th><th>Windows (total)</th>{headings}</tr></thead><tbody>{''.join(rr)}</tbody></table></div>
<p>{escape(d['protocol'])}</p><p>Masked descriptor encoder reconstructs hidden covariance/power feature entries. The raw and SSL heads use fixed class/domain weighting; fusion averages scores. No raw EEG waveform reconstruction.</p>
<h2>BNCI 2b · Joint-source two-hand transfer</h2><p>{b['methods']['a_only']['n_windows']:,} retained E trials. Target B calibration reference uses task/artifact-selected epochs; optional labeled budget is eight trials per person.</p><div class="scroll"><table><thead><tr><th>Method</th><th>Mean participant BA</th><th>Pooled accuracy</th></tr></thead><tbody>{bb}</tbody></table></div><p>{escape(b['protocol'])}</p>
<h2>Limitations</h2><p>Historical cohorts, not blind prospective validation. 2a overlapping windows are correlated. Two-hand and five-state results are not comparable. The best observed method is exploratory and not independently selected. Existing conservative command behavior is unchanged; no headset, command-trigger or clinical validation.</p><p><a href="metrics.json">Aggregate JSON</a> · No private EEG or individual profiles</p></main></body></html>"""
    Path(output_path).write_text(h,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v1.3.0")
    a=p.parse_args();root=Path(a.directory);generate(root/"metrics.json",root/"report.html")
if __name__=="__main__":main()
