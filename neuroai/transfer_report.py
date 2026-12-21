"""Generate a local, aggregate-only HTML transfer report."""
import argparse, json
from html import escape
from pathlib import Path

NAMES = {
    "v10_zero_target": "v1.0 pooled",
    "v10_one_labeled_run": "v1.0 pooled + personal",
    "zero_target_source_ensemble": "Source ensemble",
    "zero_target_pooled_ensemble": "Pooled + ensemble",
    "unlabeled_run_aligned_pool": "Aligned pool",
    "unlabeled_run_aligned_ensemble": "Aligned ensemble",
    "one_labeled_run_aligned_pool": "Aligned pool + personal",
    "one_labeled_run_aligned_ensemble": "Aligned ensemble + personal",
    "one_labeled_run_combined": "Raw/ aligned combination",
}

def mode(k):
    if "one_labeled_run" in k:return "1 labeled T run"
    if k.startswith("unlabeled"):return "1 unlabeled T run"
    return "No target T data"

def generate(metrics_path, output_path):
    d=json.loads(Path(metrics_path).read_text())
    if d["version"]!="1.1.0" or set(d["methods"])!=set(NAMES):
        raise ValueError("Expected the complete v1.1 transfer metrics.")
    rows=[]
    for k,m in d["methods"].items():
        ba=100*m["mean_subject_balanced_accuracy"]
        if not 0<=ba<=100:raise ValueError("Invalid balanced accuracy.")
        recalls="".join(f"<td>{100*r:.1f}%</td>" for r in m["class_recall"])
        rows.append(f"<tr><th>{escape(NAMES[k])}</th><td>{escape(mode(k))}</td>"
                    f"<td><div class='bar'><span style='width:{ba:.3f}%'></span>"
                    f"<b>{ba:.2f}%</b></div></td><td>{100*m['pooled_accuracy']:.2f}%</td>{recalls}</tr>")
    n=next(iter(d["methods"].values()))["n_windows"]
    headings="".join(f"<th>{escape(x.title())} recall</th>" for x in d["labels"])
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI v1.1 transfer benchmark</title>
<style>
:root{{color-scheme:light dark;--muted:#65748c}}body{{font:16px system-ui,sans-serif;margin:0;padding:2rem;line-height:1.5}}
main{{max-width:1180px;margin:auto}}h1{{font-size:clamp(1.7rem,4vw,2.7rem);line-height:1.15}}
small,p.note{{color:var(--muted)}}.facts{{display:flex;gap:1rem;flex-wrap:wrap}}.facts div{{border:1px solid #8292a6;border-radius:.7rem;padding:1rem;flex:1;min-width:10rem}}.facts strong{{display:block;font-size:1.7rem}}table{{border-collapse:collapse;width:100%;text-align:left}}th,td{{padding:.7rem;border-bottom:1px solid #8a97a64a;white-space:nowrap}}thead{{font-size:.8rem}}.bar{{position:relative;min-width:120px;padding:.4rem;background:#8a97a61f;border-radius:.3rem;overflow:hidden}}.bar span{{position:absolute;inset:0 auto 0 0;background:#0da5a650}}.bar b{{position:relative}}.scroll{{overflow-x:auto}}footer{{margin-top:2rem}}
@media(prefers-color-scheme:dark){{:root{{--muted:#aebdd2}}}}
</style></head><body><main><small>NEUROAI / RESEARCH BENCHMARK / v1.1.0</small>
<h1>Cross-person EEG transfer</h1><p>Paired retrospective evaluation. Mean participant balanced accuracy (BA) weights each state equally.</p>
<div class="facts"><div><strong>{int(d['participants'])}</strong>Participants</div><div><strong>{int(n):,}</strong>Valid labeled E windows</div><div><strong>{int(d['source_participants_per_fold'])}</strong>Source users per fold</div><div><strong>{int(d['total_target_reference_quality_valid_windows']):,}</strong>Unlabeled reference windows across folds</div></div>
<h2>Fixed methods</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Target access</th><th>Mean BA</th><th>Pooled accuracy</th>{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>Protocol and limits</h2><p>{escape(d['protocol'])}</p><p>Five states: idle proxy, left, right, feet, tongue. Each E session is scored with models fit using other participants' T sessions. The target first T run is used only by the specified calibration methods. Calibration reference has no cue or artifact-label filtering. Equal-weight mixtures were specified before E scoring.</p>
<p>Unlabeled calibration is not zero target data. Overlapping windows are not independent observations. The same historical dataset was used in prior development; a new cohort is needed. No command precision, false-trigger, hardware, or clinical validation is implied. Existing conservative virtual-command path remains unchanged.</p>
<footer><a href="metrics.json">Aggregate JSON</a> · No raw EEG or per-participant model parameters</footer></main></body></html>"""
    Path(output_path).write_text(html, encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",default="reports/v1.1.0")
    a=p.parse_args();root=Path(a.directory)
    generate(root/"metrics.json",root/"report.html")

if __name__=="__main__":main()
