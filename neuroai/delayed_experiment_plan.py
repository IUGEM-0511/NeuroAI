"""Offline design generator only: no participant data or device control.
Balanced randomized same-direction-cue imagery vs attention-only contrasts.
"""
import argparse,json
from pathlib import Path
import numpy as np

def plan(blocks=10,seed=46):
    if not isinstance(blocks,int) or blocks<1:raise ValueError("Positive block count required")
    rng=np.random.default_rng(seed);conditions=[(s,go) for s in ("left","right") for go in (False,True)]
    out=[]
    for b in range(blocks):
        for idx in rng.permutation(4):
            side,go=conditions[idx]
            # Identical arrow per direction in go and no-go. Instructed
            # context comes before the fixation, then no new directional cue.
            out.append(dict(block=b,trial=len(out),cue=side,instruction="imagine" if go else "attend_only",
                label=side if go else "nonmotor",instruction_seconds=1.5,fixation_seconds=2,
                directional_arrow_seconds=1.25,post_arrow_task_seconds=3.0,
                blank_seconds=float(rng.uniform(2,3))))
    return dict(status="proposed protocol only; not conducted",seed=seed,blocks=blocks,
        safeguards="No device interaction. Ethics review and participant consent needed before human collection. Verify eyes/EMG and actual cue timing; monitor compliance.",trials=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--blocks",type=int,default=10);p.add_argument("--seed",type=int,default=46);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(plan(a.blocks,a.seed),indent=2)+"\n")
