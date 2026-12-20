"""v0.5 retrospective cross-session calibration on 9 BNCI participants."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from .calibration_data import load_session
from .eegnet_benchmark import scores
from .external_benchmark import download,load_transfer
from .personalization import (features,calibration_indices,choose_and_fit,candidates,
                              save_profiles,load_profiles,CANDIDATES)

BUDGETS=(8,16,32,None)
THRESHOLDS=(.6,.7,.8,.9)


def selective(y,p):
    rows=[]
    for threshold in THRESHOLDS:
        take=p.max(1)>=threshold
        rows.append({"threshold":threshold,"coverage":float(take.mean()),
                     "accepted":int(take.sum()),"accuracy":float((p.argmax(1)[take]==y[take]).mean()) if take.any() else None})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data");p.add_argument("--output",default="reports/v0.5.0")
    p.add_argument("--transfer",default="benchmarks/v0.4.0/transfer_model.json")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
    paths=download(Path(args.cache)/"bnci");net=load_transfer(args.transfer)
    training=load_session(paths,"T")
    f=features(net,training.x)
    profiles={}
    selection={}
    for budget in BUDGETS:
        name="full" if budget is None else str(budget)+"_per_class"
        profiles[name]={};selection[name]={}
        for subject in range(1,10):
            ix=np.flatnonzero(training.subjects==subject)
            ix=ix[calibration_indices(training.y[ix],budget)]
            profile=choose_and_fit(f.subset(ix),training.y[ix],training.runs[ix])
            key=str(subject);profiles[name][key]=profile
            selection[name][key]={k:v for k,v in profile.items() if k!="state"}
            print(name,subject,profile["choice"],profile["calibration_trials"],flush=True)
    # Save all fitted models before the E-session EEG or labels are opened.
    save_profiles(profiles,dest/"personalized_profiles.json")
    loaded=load_profiles(dest/"personalized_profiles.json")
    test=load_session(paths,"E");ft=features(net,test.x)
    result={"version":"0.5.0","protocol":"Retrospective session T calibration / separate session E evaluation; same participants, no E labels or E EEG used in fitting/selection; both sessions were reported zero-shot in v0.4.0.",
            "selection":"Per-participant out-of-fold balanced accuracy on calibration T (run-grouped where feasible, otherwise stratified trial-level); fixed candidate set and hyperparameters; ties prefer earlier candidate order.",
            "source":"BNCI 2014-001 (BCI Competition IV 2a), v0.4 frozen PhysioNet transfer backbone",
            "calibration_manifest":training.manifest,"evaluation_manifest":test.manifest,
            "zero_shot":scores(test.y,ft.base.argmax(1),test.subjects),
            "zero_shot_selective":selective(test.y,ft.base),"budgets":{},"selection_details":selection}
    for name,people in profiles.items():
        out=np.empty_like(ft.base);candidate_out={n:np.empty_like(ft.base) for n in CANDIDATES}
        for subject in range(1,10):
            ix=np.flatnonzero(test.subjects==subject);key=str(subject)
            preds=candidates(ft.subset(ix),people[key]["state"])
            for n in CANDIDATES:candidate_out[n][ix]=preds[n]
            out[ix]=preds[people[key]["choice"]]
            rest=candidates(ft.subset(ix),loaded[name][key]["state"])[loaded[name][key]["choice"]]
            np.testing.assert_allclose(out[ix],rest,atol=1e-6)
        result["budgets"][name]={"metrics":scores(test.y,out.argmax(1),test.subjects),
                                 "candidate_diagnostics":{n:scores(test.y,p.argmax(1),test.subjects) for n,p in candidate_out.items()},
                                 "selective":selective(test.y,out),
                                 "calibration_trials":sum(q["calibration_trials"] for q in people.values())}
        print(name,result["budgets"][name]["metrics"]["mean_subject_balanced_accuracy"],flush=True)
    result["portable_predictions_verified"]=len(test.y)*len(BUDGETS)
    (dest/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":main()
