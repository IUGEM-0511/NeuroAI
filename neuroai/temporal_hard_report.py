"""Generate a private aggregate-only v3.3 offline benchmark report."""
import argparse,json
from pathlib import Path
from .openbmi_spatial_report import table,rate
from .temporal_hard_benchmark import REPORT

def render(m):
    d=m["data"]
    out=["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>NeuroAI v3.3 temporal &amp; hard samples</title>",
         """<style>body{font:16px system-ui;background:#f6f8fa;color:#15263b;max-width:1180px;margin:auto;padding:24px}h1{font-size:2rem}h2{margin-top:30px}p{line-height:1.6}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;background:white;margin:12px 0}td,th{padding:10px 12px;text-align:left;border-bottom:1px solid #dbe3ef;white-space:nowrap}th{background:#e9eff6}aside{padding:16px;border-left:4px solid #9a671e;background:#fff3dc}</style>""",
         "<h1>NeuroAI v3.3.0 · Difficult motor imagery and hierarchical temporal evidence</h1>",
         f"<p>{d['openbmi_reused_bdf']} previously evaluated OpenBMI BDFs; {d['cho_new_bdf']} new Cho2017 BDFs ({d['cho_bytes']/1e9:.2f} GB); {d['cho_segments']} new cue or no-cue proxy segments. Independent dataset participants, no target labels for source-only training or calibration.</p>",
         "<aside><strong>No new live command policy approved.</strong> Cho BIDS cue ordering and protocol differ from OpenBMI. Cue-free intervals are idle proxies, not independently proven absence of movement intent. No real-time or device safety certification.</aside>",
         "<p>Same trial identities across ablations. Pilot trials 0–39; difficulty-labelled training examples 40–59; final primary models train on 0–59. Middle 60–79 calibrates weights and verifier; last 80–99 calibrates thresholds. Within-person/class interpolation is in feature space only, never counted as recorded EEG. Mean, signed change and absolute change across two 1.5 s windows.</p>"]
    for k,title in (("development","Prior development"),("retrospective_combined","Prior cross-date offline replay"),
                    ("prior_online_combined","Prior online v3.1 replay"),("new_online_combined","Prior online v3.2 replay"),
                    ("cho_audit","Independent Cho2017 audit"),("cho_final","Independent Cho2017 final test"),("cho_combined","Independent Cho2017 pooled descriptive")):
        s=m["groups"][k];rows=[["Method","Correct left","Correct right","Idle→left","Idle→right","Left→right","Right→left","Total wrong","Accepted precision"]]
        for name,v in s["methods"].items():
            l=v["left"];r=v["right"];f=v["fixation_proxy"];wrong=f["left"]+f["right"]+l["right"]+r["left"];correct=l["left"]+r["right"]
            rows.append([name,rate(l["left"],l["total"]),rate(r["right"],r["total"]),f["left"],f["right"],l["right"],r["left"],wrong,rate(correct,correct+wrong)])
        out.extend([f"<h2>{title} ({s['people']} people)</h2>",f"<p>{s['supported']} supported profiles; {s['segments']} segments including {s['quality_rejected']} quality rejects.</p>",table(rows)])
        out.append(table([["Matched valid-input AUC","Movement vs no-cue proxy","Conditional right vs left"]]+[[name,f"{s['movement_auc'][name]['median']:.3f}" if s["movement_auc"][name]["median"] is not None else "n/a",
              f"{s['hand_auc'][name]['median']:.3f}" if s["hand_auc"][name]["median"] is not None else "n/a"] for name in ("mean","temporal","hard","mix")]))
        out.append(table([["Difficult baseline-score subset","Weak motion detected","False-motion idle rejected","Previously confused hand corrected"]]+[[name,rate(v["weak_detected"],v["weak_true_movement"]),rate(v["hard_idle_rejected"],v["hard_idle"]),rate(v["hand_corrected"],v["confused_hand"])] for name,v in s["hard_diagnostics"].items()]))
        if k in ("new_online_combined","cho_combined"):
            out.append(table([["Recovery bottleneck","Segments"]]+list(s["rejection_pipeline"].items())))
    out.append("<h2>Risk gate</h2>")
    for k in ("screen_openbmi","screen_cho_audit","screen_cho_final"):
        s=m[k];out.append(f"<p>{k}: empirical={s['empirical']}, statistical={s['statistical']}, promoted={s['promoted']}; {s['reason']}.</p>")
    out.append("<h2>Source</h2><p>OpenBMI Lee et al. 2019 <a href='https://doi.org/10.1093/gigascience/giz002'>paper</a>; Cho et al. 2017 <a href='https://doi.org/10.5524/100295'>GigaDB source</a>, <a href='https://data.nemar.org/nm000245/v1.0.2/'>pinned BIDS derivative</a>. Shared named nine channels, resample each completed window to 250 Hz. No external participant labels enter model fitting, cutoff selection or local profiles. No individual output, raw EEG, model weights or features in aggregate report.</p></html>")
    return "".join(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=REPORT);a=p.parse_args()
    (a.report/"report.html").write_text(render(json.loads((a.report/"metrics.json").read_text())),encoding="utf-8")
if __name__=="__main__":main()
