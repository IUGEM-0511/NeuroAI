"""Follow-up standalone raw signal guard diagnostic; not end-to-end classification."""
import argparse
from pathlib import Path
import numpy as np
from .command_data import download_dataset,runs,stream_truth,quality
from .reliable_benchmark import full_grid
from .hybrid_benchmark import rest_raw
from .robust_transfer_benchmark import REST_SUBJECTS
from .adaptive_benchmark import fetch_rest_set
from .command_benchmark import write
from .signal_guard import SignalShiftGuard,shift_features,UPPER_QUANTILE

LEVELS=(0,5,10,15)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v1.4.0/guard_metrics.json");p.add_argument("--preloaded",action="store_true")
    a=p.parse_args()
    if not a.preloaded:download_dataset(a.cache,"a")
    totals={str(k):{"windows":0,"quality_valid":0,"guard_accepted":0} for k in LEVELS}
    guards=[]
    for s in range(1,10):
        _,raw,*_=next(runs(Path(a.cache)/"bnci2a"/f"A{s:02d}T.mat","a"))
        _,x,ok=full_grid(raw);guard=SignalShiftGuard.fit(x[ok]);guards.append(guard)
        rngs={k:np.random.default_rng((1400+s) if k==10 else (14000+k*100+s)) for k in LEVELS}
        for _,raw,starts,labels,bad in runs(Path(a.cache)/"bnci2a"/f"A{s:02d}E.mat","a"):
            ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,labels,bad);x=x[ok&(truth>=0)]
            for k in LEVELS:
                w=x if k==0 else (x+rngs[k].normal(0,k,x.shape)).astype(np.float32)
                valid=quality(w);r=totals[str(k)];r["windows"]+=len(w);r["quality_valid"]+=int(valid.sum())
                if valid.any():r["guard_accepted"]+=int(guard.accept(w[valid]).sum())
        print("Guard scored E",s,flush=True)
    for r in totals.values():
        r["guard_coverage_all"]=r["guard_accepted"]/r["windows"]
        r["quality_coverage_all"]=r["quality_valid"]/r["windows"]
    paths=[Path(a.cache)/"rest"/f"S{s:03d}R{r:02d}.edf" for s in REST_SUBJECTS for r in (1,2)]
    if not a.preloaded:paths=fetch_rest_set(a.cache,REST_SUBJECTS)
    rest={}
    for path in paths:
        x,ok,_=rest_raw(path);z=shift_features(x[ok]);state="eyes_open" if path.name.endswith("R01.edf") else "eyes_closed"
        r=rest.setdefault(state,{"recordings":0,"model_windows":0,"quality_valid":0,"guard_accepted":0})
        r["recordings"]+=1;r["model_windows"]+=len(x)*9;r["quality_valid"]+=int(ok.sum())*9
        r["guard_accepted"]+=sum(int(g.accept_features(z).sum()) for g in guards)
    for r in rest.values():r["guard_coverage_all"]=r["guard_accepted"]/r["model_windows"]
    d={"version":"1.4.0","protocol":"Follow-up diagnostic after observing confidence-only failure on noisy E. Fixed raw amplitude and band-ratio upper limits fitted only on first T reference, no E labels or features in thresholds. 0/5/10/15 µV synthetic noise on matched E windows; 10 µV uses same seed as main benchmark. Historical E and rest, no independent prospective validation. Guard-only coverage, NOT combined classification accuracy.",
       "upper_quantile":UPPER_QUANTILE,"noise_levels_uv":totals,"external_rest":rest}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
    print(d,flush=True)
if __name__=="__main__":main()
