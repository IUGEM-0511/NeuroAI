"""Generate a self-contained aggregate report; never include raw EEG."""
from html import escape
from pathlib import Path

NAMES = {"majority":"Majority / chance reference","bandpower_lr_3ch":"3-channel logistic regression",
         "spectral_lr_9ch":"9-channel spectral logistic regression","csp_lda_9ch":"9-channel CSP + LDA",
         "spectral_mlp_9ch":"9-channel neural network (MLP)"}


def render_benchmark(r, path):
    winner=r["selected_model"]
    def table(results):
        rows=[]
        for name, m in results.items():
            val=m["mean_subject_balanced_accuracy"]
            marker=" · selected" if name==winner else ""
            rows.append(f'<tr><td>{escape(NAMES[name]+marker)}</td><td><div class="bar-track"><div class="bar" style="width:{val*100:.2f}%"></div></div></td><td>{val:.1%}</td><td>{m["accuracy"]:.1%}</td></tr>')
        return '<table><thead><tr><th>Model</th><th>Balanced accuracy</th><th>Mean / participant</th><th>Pooled accuracy</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
    hold=r["holdout"][winner]
    scores=''.join(f'<tr><td>{row["subject"]}</td><td>{row["trials"]}</td><td>{row["balanced_accuracy"]:.1%}</td></tr>' for row in hold["per_subject"])
    cm=hold["confusion_matrix"]
    html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NeuroAI | Real EEG benchmark</title>
<style>*{{box-sizing:border-box}}body{{font-family:system-ui,sans-serif;color:#142a36;background:#eff4f5;margin:0}}main{{max-width:1000px;margin:auto;padding:28px 20px}}header{{border-bottom:1px solid #bfd0d5;padding-bottom:20px}}h1{{font-size:32px;margin:5px 0}}h2{{font-size:20px;margin:0 0 12px}}p{{line-height:1.6}}section{{padding:20px;background:white;border:1px solid #d4e0e3;border-radius:12px;margin:18px 0;overflow-x:auto}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-top:20px}}.metric{{border:1px solid #cbdcdd;background:white;padding:16px;border-radius:10px}}strong.num{{font-size:29px;color:#007c83;display:block}}.muted{{color:#536e7a}}table{{width:100%;border-collapse:collapse;min-width:460px}}th,td{{border-bottom:1px solid #dce5e8;padding:10px;text-align:left}}.bar-track{{height:10px;min-width:100px;background:#e0ecec;border-radius:5px;position:relative}}.bar-track:after{{position:absolute;left:50%;height:100%;border-left:2px dashed #555;content:""}}.bar{{height:10px;background:#018891;border-radius:5px}}footer{{font-size:14px;color:#526a75}}</style>
<main><header><div class="muted">NeuroAI / v0.2.0 · REAL HUMAN EEG</div><h1>Motor imagery benchmark</h1><p>PhysioNet EEGMMIDB v1.0.0 · S001–S020 · participant-disjoint evaluation</p></header>
<div class="grid"><div class="metric">Participants<strong class="num">{r['n_subjects']}</strong></div><div class="metric">Usable trials<strong class="num">{r['n_usable_trials']}</strong></div><div class="metric">Held-out participants<strong class="num">{hold['n_subjects']}</strong></div><div class="metric">Selected holdout score<strong class="num">{hold['mean_subject_balanced_accuracy']:.1%}</strong></div></div>
<section><h2>Development model comparison</h2><p>Leave-one-participant-out on S001–S015; model selected by mean per-person balanced accuracy. Dashed line: 50% reference.</p>{table(r['development'])}</section>
<section><h2>Unseen participant evaluation</h2><p>Final models fit on all 15 development participants and tested on S016–S020. Selection was fixed before evaluating the holdout.</p>{table(r['holdout'])}</section>
<section><h2>Selected model by unseen participant</h2><p>{escape(NAMES[winner])}</p><table><thead><tr><th>Participant</th><th>Trials</th><th>Balanced accuracy</th></tr></thead><tbody>{scores}</tbody></table></section>
<section><h2>Selected model confusion matrix</h2><table><tr><th>Actual / predicted</th><th>Left</th><th>Right</th></tr><tr><th>Left</th><td>{cm[0][0]}</td><td>{cm[0][1]}</td></tr><tr><th>Right</th><td>{cm[1][0]}</td><td>{cm[1][1]}</td></tr></table></section>
<section><h2>Method and limitations</h2><p>Runs 4, 8 and 12; T1=left, T2=right; 160 Hz; 0.5–2.5 s after cue; 9 motor-area electrodes; fixed peak-to-peak threshold of 500 µV. {r['n_rejected_trials']} annotated trials were excluded. Data-dependent scaling and CSP fitting occur only on training folds.</p><p>Only 20 of 109 participants were used, with 5 unseen participants. Artifact rejection may change the evaluated distribution. The fixed MLP reached its iteration limit in {r["development"]["spectral_mlp_9ch"]["convergence_warnings"]} of 15 development folds, making its score exploratory. Results are exploratory, not evidence of clinical performance, general thought reading, real-time use, or robustness across devices.</p></section>
<footer>Public source: <a href="{escape(r['dataset'])}">PhysioNet EEG Motor Movement/Imagery Dataset</a>. Aggregate metrics only. No raw neural recordings included.</footer></main></html>"""
    Path(path).write_text(html,encoding="utf-8")
