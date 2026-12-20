"""BNCI session-specific loader preserving chronological trial/run identity."""
from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
from scipy.io import loadmat

from .external_benchmark import TARGET_IX, target_epoch

@dataclass
class Session:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    runs: np.ndarray
    starts: np.ndarray
    manifest: list


def load_session(paths, session):
    if session not in ("T", "E"):
        raise ValueError("Expected T or E session.")
    xs,ys,ss,rr,tt,manifest=[],[],[],[],[],[]
    for path in sorted(Path(p) for p in paths if Path(p).stem.endswith(session)):
        subject=int(path.stem[1:3])
        row={"file":path.name,"subject":subject,"session":session,
             "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
             "annotated":0,"excluded_artifact":0,"excluded_quality":0,"retained":0}
        for index,run in enumerate(np.atleast_1d(loadmat(path,struct_as_record=False,squeeze_me=True)["data"])):
            labels=np.atleast_1d(run.y)
            if not labels.size:continue
            starts=np.atleast_1d(run.trial);artifact=np.atleast_1d(run.artifacts)
            if not len(labels)==len(starts)==len(artifact) or run.fs!=250 or run.X.shape[1]!=25:
                raise ValueError("Unexpected BNCI run schema.")
            if list(map(str,np.atleast_1d(run.classes)))[:2]!=["left hand","right hand"]:
                raise ValueError("Unexpected label definitions.")
            for start,y,bad in zip(starts,labels,artifact):
                if y not in (1,2):continue
                row["annotated"]+=1
                if bad:row["excluded_artifact"]+=1;continue
                onset=int(start)-1
                try:x=target_epoch(run.X[onset+625:onset+1375,TARGET_IX].T,250)
                except ValueError:row["excluded_quality"]+=1;continue
                xs.append(x);ys.append(int(y)-1);ss.append(subject);rr.append(index);tt.append(onset)
                row["retained"]+=1
        manifest.append(row)
        print("BNCI",path.name,row["retained"],flush=True)
    if len(manifest)!=9 or sum(r["annotated"] for r in manifest)!=1296:
        raise ValueError("Expected 9 subjects and 1296 annotated hand trials for session.")
    return Session(np.stack(xs),np.array(ys),np.array(ss),np.array(rr),np.array(tt),manifest)
