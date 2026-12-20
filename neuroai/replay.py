"""Past-only recorded EEG replay, with no hardware or actuator integration."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.io import loadmat
import torch

from .external_benchmark import COMMON,TARGET_IX,target_epoch,load_transfer,download
from .personalization import load_profiles,features,candidates,predict_personalized
from .eegnet_benchmark import scores

HELD_OFFSETS=(5.0,5.5,6.0)  # seconds from trial onset; cue at 2 seconds
RATE=250
WINDOW=3*RATE


class RollingBuffer:
    """Trailing sample buffer; no output before a complete three-second window."""
    def __init__(self,channels=len(COMMON),samples=WINDOW):
        if channels<1 or samples<1:raise ValueError("Invalid buffer dimensions.")
        self.channels=channels;self.samples=samples;self.received=0
        self.data=np.empty((channels,0),dtype=np.float64)

    def push(self,chunk):
        chunk=np.asarray(chunk,dtype=np.float64)
        if chunk.ndim!=2 or chunk.shape[0]!=self.channels:
            raise ValueError("Expected channels x samples.")
        self.received+=chunk.shape[1]
        self.data=np.concatenate((self.data,chunk),axis=1)[:,-self.samples:]

    def window(self):
        if self.data.shape[1]<self.samples:raise ValueError("Buffer not ready.")
        return self.data.copy()


def collect_run(run,run_id):
    """Feed samples chronologically to each cue-gated endpoint; retain no future samples."""
    if int(run.fs)!=RATE or run.X.shape[1]!=25:raise ValueError("Unexpected run layout.")
    labels=np.atleast_1d(run.y)
    if not labels.size:return [],[]
    onsets=np.atleast_1d(run.trial);flags=np.atleast_1d(run.artifacts)
    if not len(labels)==len(onsets)==len(flags):raise ValueError("Trial annotation mismatch.")
    schedule=[]
    for start,label,bad in zip(onsets,labels,flags):
        if label not in (1,2):continue
        for offset in HELD_OFFSETS:
            schedule.append((int(start)-1+round(offset*RATE),int(start)-1,int(label)-1,bool(bad),offset))
    schedule.sort()
    buf=RollingBuffer();last=0;events=[];epochs=[]
    for end,start,label,bad,offset in schedule:
        if end>len(run.X):raise ValueError("Cue outside recording.")
        # The caller feeds only recorded samples strictly before the output timestamp.
        buf.push(run.X[last:end,TARGET_IX].T)
        last=end
        event={"time_s":end/RATE,"onset_s":start/RATE,"offset_s":offset,"run":run_id,
               "label":label,"state":"artifact_flag" if bad else "quality_rejected"}
        if not bad:
            try:
                ep=target_epoch(buf.window(),RATE)
                # Exact trailing-window parity check.
                np.testing.assert_allclose(ep,target_epoch(run.X[end-WINDOW:end,TARGET_IX].T,RATE),atol=1e-7)
                event["state"]="ready";event["epoch_index"]=len(epochs);epochs.append(ep)
            except ValueError:pass
        events.append(event)
    return events,epochs


def predict_events(model,profile,events,epochs):
    if not epochs:return
    probability=predict_personalized(model,np.stack(epochs),profile)
    for e in events:
        if e["state"]=="ready":
            p=probability[e.pop("epoch_index")]
            e["probabilities"]=[float(v) for v in p]


def dashboard_data(run,events,subject,run_id,choice):
    # Local dashboard only; no recording samples are included in published aggregate metrics.
    dec=10
    trace=run.X[::dec][:,[TARGET_IX[COMMON.index("C3")],TARGET_IX[COMMON.index("C4")]]]
    samples=[[round(float(v),3) if np.isfinite(v) else None for v in row] for row in trace]
    return {"subject":subject,"run":run_id,"sample_rate":RATE/dec,"duration":len(run.X)/RATE,
            "channels":["C3","C4"],"samples":samples,"events":events,"choice":choice}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data");p.add_argument("--output",default="reports/v0.5.0")
    p.add_argument("--profiles",default="reports/v0.5.0/personalized_profiles.json")
    p.add_argument("--transfer",default="benchmarks/v0.4.0/transfer_model.json")
    p.add_argument("--subject",type=int,default=1);p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if not 1<=a.subject<=9:p.error("Subject must be 1..9")
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model=load_transfer(a.transfer);profiles=load_profiles(a.profiles)["full"]
    paths=download(Path(a.cache)/"bnci");dest=Path(a.output);dest.mkdir(parents=True,exist_ok=True)
    aggregate=[];bench=[];chosen=None
    for path in [q for q in paths if q.stem.endswith("E")]:
        subject=int(path.stem[1:3]);profile=profiles[str(subject)]
        for ri,run in enumerate(np.atleast_1d(loadmat(path,struct_as_record=False,squeeze_me=True)["data"])):
            events,epochs=collect_run(run,ri)
            if not events:continue
            predict_events(model,profile,events,epochs)
            for e in events:e["subject"]=subject
            aggregate.extend(events)
            if subject==a.subject and chosen is None and epochs:
                chosen=dashboard_data(run,events,subject,ri,profile["choice"])
                # Single-window processing measurement excludes acquisition and file loading.
                for ep in epochs[:20]:
                    start=time.perf_counter();predict_personalized(model,ep[None],profile)
                    bench.append((time.perf_counter()-start)*1000)
        print("Replay finished subject",subject,flush=True)
    result={}
    for offset in HELD_OFFSETS:
        expected=[e for e in aggregate if e["offset_s"]==offset]
        ready=[e for e in expected if e["state"]=="ready"]
        y=np.array([e["label"] for e in ready]);g=np.array([e["subject"] for e in ready])
        prob=np.array([e["probabilities"] for e in ready])
        take=prob.max(1)>=.8
        result[str(offset)]={"scheduled":len(expected),"rejected":len(expected)-len(ready),
                             "metrics":scores(y,prob.argmax(1),g),
                             "threshold_0_8":{"accepted":int(take.sum()),"coverage_of_ready":float(take.mean()),
                                              "accuracy":float((prob.argmax(1)[take]==y[take]).mean()) if take.any() else None}}
    out={"version":"0.5.0","protocol":"Recorded BNCI E-session chronological cue-gated replay; 250 Hz trailing 3 s windows; endpoints 5.0, 5.5, 6.0 s from trial onset; no future samples, labels only for scoring; uses full-session T profiles.",
         "limitations":"Offline replay, not live hardware; known hand-trial schedule and artifact flags; no evaluation of spontaneous commands or idle false positives; zero-phase filtering limited to completed trailing window.",
         "windows":result,"single_window_cpu_ms":{"n":len(bench),"median":float(np.median(bench)),"p95":float(np.quantile(bench,.95))},
         "replay_dashboard_subject":a.subject}
    reference=dest/"metrics.json"
    if reference.exists():
        earlier=json.loads(reference.read_text())["budgets"]["full"]["metrics"]
        canonical=result["5.5"]["metrics"]
        if canonical["confusion_matrix"]!=earlier["confusion_matrix"] or canonical["n_trials"]!=earlier["n_trials"]:
            raise AssertionError("Canonical replay and batch evaluation disagree.")
        out["canonical_batch_comparison"]="Verified matching confusion matrix and evaluation trial count."
    (dest/"replay_metrics.json").write_text(json.dumps(out,indent=2)+"\n")
    from .replay_dashboard import render_dashboard
    render_dashboard(chosen,dest/"replay_dashboard.html")
    print("Replay results saved",flush=True)

if __name__=="__main__":main()
