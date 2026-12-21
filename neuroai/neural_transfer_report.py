"""Generate aggregate-only v1.2 HTML report, without participant parameters."""
import argparse,json
from html import escape
from pathlib import Path

NAMES={
    "v11_unlabeled_aligned_pool":"v1.1 aligned pool",
    "v11_one_run_aligned_ensemble":"v1.1 aligned ensemble + personal",
    "neural_unlabeled_one_run":"Neural source + reference",
    "neural_one_labeled_run":"Neural fine-tuned",
    "fusion_unlabeled_one_run":"Classical + neural reference",
    "fusion_one_labeled_run":"Classical + neural personalized",
}

def generate(metrics_path,output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.2.0" or set(d["methods"])!=set(NAMES):
        raise ValueError("Expected complete v1.2 metrics.")
    def row(name,mode,m):
        ba=100*m["mean_subject_balanced_accuracy"]
        if not 0<=ba<=100:raise ValueError("Invalid metric.")
        cells="".join(f"<td>{100*r:.2f}%</td>" for r in m["class_recall"])
        return f"<tr><th>{escape(name)}</th><td>{escape(mode)}</td><td><div class='bar'><span style='width:{ba:.4f}%'></span><b>{ba:.2f}%</b></div></td><td>{100*m['pooled_accuracy']:.2f}%</td>{cells}</tr>"
    def header(labels):
        return "<thead><tr><th>Method</th><th>Target calibration</th><th>Mean participant BA</th><th>Pooled accuracy</th>"+"".join(f"<th>{escape(l.title())} recall</th>" for l in labels)+"</tr></thead>"
    rr=[]
    for k,m in d["methods"].items():
        mode="1 unlabeled task run" if "unlabeled" in k else "1 labeled task run"
        rr.append(row(NAMES[k],mode,m))
    b=d["cross_dataset"]
    bb=[row("Neural source + reference","Task-selected B T reference",b["reference_only"]),
        row("Neural fine-tuned","All labeled B T trials",b["labeled_adaptation"])]
    n=next(iter(d["methods"].values()))["n_windows"]
    h=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroAI v1.2 neural transfer</title><style>
:root{{color-scheme:light dark;--muted:#64748b}}body{{font:16px system-ui,sans-serif;margin:0;padding:2rem;line-height:1.5}}
main{{max-width:1200px;margin:auto}}h1{{font-size:clamp(1.8rem,4vw,2.7rem);line-height:1.2}}small{{color:var(--muted)}}
.facts{{display:flex;gap:1rem;flex-wrap:wrap}}.facts div{{border:1px solid #8292a6;border-radius:.7rem;padding:1rem;flex:1;min-width:10rem}}.facts strong{{display:block;font-size:1.7rem}}
table{{width:100%;border-collapse:collapse;text-align:left}}th,td{{padding:.7rem;border-bottom:1px solid #8a97a64a;white-space:nowrap}}thead{{font-size:.8rem}}
.bar{{position:relative;min-width:120px;padding:.35rem;background:#8292a61c;border-radius:.3rem;overflow:hidden}}.bar span{{position:absolute;inset:0 auto 0 0;background:#0da5a650}}.bar b{{position:relative}}.scroll{{overflow-x:auto}}
@media(prefers-color-scheme:dark){{:root{{--muted:#aebdd2}}}}
</style></head><body><main><small>NEUROAI / v1.2.0 / RETROSPECTIVE RESEARCH</small>
<h1>Neural cross-participant transfer</h1><p>EEGNet-inspired temporal and spatial filters with log-power pooling, fixed E-session evaluation. BA weights each class equally.</p>
<div class="facts"><div><strong>{int(d['participants'])}</strong>Held-out participants</div><div><strong>{int(n):,}</strong>Matched valid labeled E windows</div><div><strong>{int(d['total_target_first_run_labeled_windows']):,}</strong>First-run labeled calibration windows across folds</div></div>
<h2>BNCI 2a · Five-state classification</h2><div class="scroll"><table>{header(d['labels'])}<tbody>{''.join(rr)}</tbody></table></div>
<p>{escape(d['protocol'])}</p>
<h2>BNCI 2b · Separate two-hand transfer</h2><p>{int(b['reference_only']['n_windows']):,} retained E trials; {int(b['target_calibration_trials']):,} B T task-selected calibration trials. Not comparable to five-state BA.</p>
<div class="scroll"><table>{header(['left','right'])}<tbody>{''.join(bb)}</tbody></table></div><p>{escape(b['protocol'])}</p>
<h2>Limitations</h2><p>Both datasets were used historically. No blind new cohort, physical headset test, or command-trigger validation. Unlabeled first-run alignment still uses target recordings; the binary reference uses task and artifact annotations for epoch selection. Overlapping 2a windows are correlated. Equal-weight fusion is a fixed exploratory classifier, not a calibrated probability or command gate. Existing command policy is unchanged.</p>
<p><a href="metrics.json">Aggregate JSON</a> · No raw EEG or individual models.</p></main></body></html>"""
    Path(output_path).write_text(h,encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",default="reports/v1.2.0")
    a=p.parse_args();root=Path(a.directory);generate(root/"metrics.json",root/"report.html")
if __name__=="__main__":main()
