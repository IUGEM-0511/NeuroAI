"""Self-contained, local HTML report with offline charts."""
import base64
from io import BytesIO
from html import escape
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
from .data import CHANNELS, LABELS


def _image(fig):
    f = BytesIO(); fig.savefig(f, format='png', dpi=125, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(f.getvalue()).decode('ascii')


def render(trials, metrics, output):
    colors = ['#007c83', '#3c63b8', '#c47936']
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, layout='constrained')
    for i, ax in enumerate(axes):
        ex = trials.x[np.flatnonzero(trials.y == i)[0]]
        for ch, color in enumerate(colors):
            ax.plot(np.arange(ex.shape[-1])/trials.fs, ex[ch], lw=.7, color=color, label=CHANNELS[ch])
        ax.set(title=LABELS[i]+' · example epoch', ylabel='Amplitude (µV)'); ax.grid(alpha=.2)
    axes[-1].set_xlabel('Seconds within epoch'); axes[0].legend(ncol=3, loc='upper right')
    waveform = _image(fig)
    fig, ax = plt.subplots(figsize=(8, 3.3), layout='constrained')
    f, power = welch(trials.x, fs=trials.fs, nperseg=int(trials.fs), axis=-1)
    for label, color in zip((0, 1), ('#007c83', '#3c63b8')):
        avg = power[trials.y == label].mean(axis=(0,1)); ax.semilogy(f, np.maximum(avg, 1e-12), label=LABELS[label], color=color)
    ax.axvspan(8, 13, alpha=.12, color='#007c83'); ax.axvspan(13, 30, alpha=.08, color='#3c63b8')
    ax.set(xlim=(2, 40), xlabel='Frequency (Hz)', ylabel='Power (µV²/Hz)'); ax.legend(); ax.grid(alpha=.2)
    spectrum = _image(fig)
    conf = metrics['confusion_matrix']; rows = ''.join(f"<tr><td>{escape(fold['group'])}</td><td>{fold['trials']}</td><td>{fold['balanced_accuracy']:.1%}</td></tr>" for fold in metrics['folds'])
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroAI | EEG report</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f6;color:#142a36;font-family:system-ui,sans-serif}}main{{max-width:1050px;margin:auto;padding:34px 20px}}header{{border-bottom:1px solid #d4dfe1;padding-bottom:20px;margin-bottom:24px}}h1{{font-size:32px;margin:0 0 5px}}h2{{font-size:19px;margin:0 0 14px}}p{{line-height:1.6}}.sub{{color:#526b77}}.notice{{padding:14px;border-left:4px solid #007c83;background:#e5f4f3;margin:18px 0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin:20px 0}}section,.stat{{background:white;border:1px solid #d3dfe1;border-radius:12px;padding:20px;margin:14px 0}}.stat{{margin:0}}.stat strong{{font-size:30px;display:block;color:#007c83}}img{{width:100%;height:auto}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;border-bottom:1px solid #dce4e6;padding:11px}}footer{{color:#526b77;font-size:.9rem}}</style>
<main><header><h1>NeuroAI</h1><div class="sub">Motor imagery · EEG research report · v0.2.0</div></header>
<div class="notice"><strong>Data source:</strong> {escape(trials.source)}<br>Offline research demonstration; not a medical device or general thought reader. Synthetic scores do not demonstrate human EEG performance.</div>
<div class="grid"><div class="stat">Balanced accuracy<strong>{metrics['balanced_accuracy']:.1%}</strong></div><div class="stat">Accuracy<strong>{metrics['accuracy']:.1%}</strong></div><div class="stat">Labeled trials<strong>{metrics['n_trials']}</strong></div><div class="stat">Held-out groups<strong>{metrics['n_groups']}</strong></div></div>
<section><h2>EEG waveforms</h2><img src="{waveform}" alt="Example left and right hand epochs from channels C3, Cz and C4"></section>
<section><h2>Average power spectrum</h2><img src="{spectrum}" alt="Class-averaged power spectral density with mu and beta bands shaded"></section>
<section><h2>Confusion matrix · held-out predictions</h2><table><thead><tr><th>Actual / predicted</th><th>Left</th><th>Right</th></tr></thead><tbody><tr><th>Left</th><td>{conf[0][0]}</td><td>{conf[0][1]}</td></tr><tr><th>Right</th><td>{conf[1][0]}</td><td>{conf[1][1]}</td></tr></tbody></table></section>
<section><h2>Cross-validation by {escape(trials.group_kind)}</h2><table><thead><tr><th>Held out</th><th>Trials</th><th>Balanced accuracy</th></tr></thead><tbody>{rows}</tbody></table><p>6 log band-power features (8–13 Hz and 13–30 Hz across C3, Cz, C4); standardized logistic regression. Entire groups are held out; standardization is fit on training data only.</p></section><footer>Generated locally. No network calls are made by this HTML report.</footer></main></html>'''
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True); output.write_text(html, encoding='utf-8')
