"""Independent physical EOG type calibration/evaluation, Kobler demo.

The source recordings separately instruct rest, horizontal, vertical and
blink. Single person, cue labels not exact observed eye-event times.
"""
import argparse
from pathlib import Path
import numpy as np
from . import identifiable_calibration_demo as source, typed_ocular as to
from .delayed_intent_benchmark import lock
MAPPING={1:0,2:2,3:3,4:1}
POLICY=dict(source=source.POLICY,mapping=MAPPING,labels="independent instructed cue, not optical event truth",model="three independent one-vs-rest physical EOG confidence classifiers (all three derived EOG channels); other eye types are competing negatives, historical thresholds confirmed before test")
def unwrap(rows):
    return np.concatenate([r[2] for r in rows]),np.concatenate([np.full(len(r[2]),MAPPING[r[1]],int) for r in rows])
def run(root,out):
    out.mkdir(parents=True,exist_ok=True);lock(out/"typed-demo-protocol.json",POLICY)
    rows,meta=source.record(root,"train");p=source.split(rows);m=to.TypeConfidence().fit(*(unwrap(a) for a in p))
    lock(out/"typed-demo-history.json",dict(source=meta,partition_trials=[len(a) for a in p],metadata=m.metadata))
    h,held=source.record(root,"test");f,y=unwrap(h);res=dict(source=held,windows=len(y),audit=m.audit(f,y))
    pred,s=m.choose(f);res["confusion"]=[[int(((y==i)&(pred==j)).sum()) for j in range(4)] for i in range(4)]
    lock(out/"typed-demo-held.json",res);print("TYPED DEMO",res,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--report",type=Path,default=Path("reports/v6.0.0"));a=p.parse_args();run(a.source,a.report)
