"""v0.3.0 full-cohort EEGNet experiment, fixed subject-disjoint split."""
import argparse
import copy
import json
import platform
from pathlib import Path
import time

import numpy as np
import scipy
import sklearn
from scipy.signal import butter,sosfiltfilt
from sklearn.metrics import balanced_accuracy_score,accuracy_score,confusion_matrix
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
import torch
from torch import nn

from .eegnet import EEGNet,mirror_eeg
from .eegnet_data import load_full, TRAIN, VALIDATION, TEST, CHANNELS, FS, SAMPLES
from .benchmark_models import CSP

CONFIGS = [
    {"name":"eegnet_8x2","seed":42,"f1":8,"depth":2,"kernel":41,"dropout":.35,"lr":.0015},
    {"name":"eegnet_16x2","seed":123,"f1":16,"depth":2,"kernel":31,"dropout":.45,"lr":.001},
]


def scores(y,p,g):
    per=[]
    for s in sorted(set(g)):
        k=g==s
        # Single-class participants cannot contribute to balanced accuracy.
        if len(np.unique(y[k]))<2: continue
        per.append({"subject":f"S{int(s):03d}","trials":int(k.sum()),
                    "balanced_accuracy":float(balanced_accuracy_score(y[k],p[k])),
                    "accuracy":float(accuracy_score(y[k],p[k]))})
    if not per: raise ValueError("No two-class participant for evaluation.")
    v=[r["balanced_accuracy"] for r in per]
    return {"mean_subject_balanced_accuracy":float(np.mean(v)),
            "std_subject_balanced_accuracy":float(np.std(v,ddof=1)) if len(v)>1 else None,
            "pooled_accuracy":float(accuracy_score(y,p)),
            "pooled_balanced_accuracy":float(balanced_accuracy_score(y,p)),
            "n_trials":len(y),"n_subjects_with_epochs":len(set(g)),"n_subjects_scored":len(per),
            "confusion_matrix":confusion_matrix(y,p,labels=[0,1]).tolist(),"per_subject":per,
            "single_class_subjects":[f"S{int(s):03d}" for s in sorted(set(g)) if len(np.unique(y[g==s]))<2]}


@torch.no_grad()
def predict_proba(model,x,batch=128):
    model.eval()
    return np.concatenate([model(torch.from_numpy(x[i:i+batch])).softmax(1).cpu().numpy()
                           for i in range(0,len(x),batch)])


def model_from(config):
    return EEGNet(len(CHANNELS),SAMPLES,config["f1"],config["depth"],config["kernel"],config["dropout"]).to(memory_format=torch.channels_last)


def train_model(config,x,y,g,xval,yval,gval,max_epochs,patience):
    torch.manual_seed(config["seed"]); rng=np.random.default_rng(config["seed"])
    model=model_from(config)
    opt=torch.optim.AdamW(model.parameters(),lr=config["lr"],weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max_epochs,eta_min=1e-4)
    # Equalize participants approximately, rather than overweighting people with more clean trials.
    counts={s:int((g==s).sum()) for s in set(g)}
    weights=np.array([1/counts[s] for s in g],dtype=np.float32)
    weights/=weights.mean()
    best=-1.; best_state=None; best_epoch=0; stale=0; history=[]
    for epoch in range(1,max_epochs+1):
        start=time.monotonic()
        model.train(); order=rng.permutation(len(y)); loss_total=0.
        for i in range(0,len(order),128):
            ix=order[i:i+128]; xx=torch.from_numpy(x[ix].copy()); yy=torch.from_numpy(y[ix].copy())
            ww=torch.from_numpy(weights[ix])
            # Train-only left/right symmetric augmentation.
            swap=torch.rand(len(ix))<.5
            if swap.any():
                xx[swap],yy[swap]=mirror_eeg(xx[swap],yy[swap])
            xx=xx+.025*torch.randn_like(xx)
            opt.zero_grad(set_to_none=True)
            loss=(nn.functional.cross_entropy(model(xx),yy,reduction="none")*ww).mean()
            loss.backward(); opt.step();model.constrain()
            loss_total+=float(loss.detach())*len(ix)
        scheduler.step()
        prob=predict_proba(model,xval); m=scores(yval,prob.argmax(1),gval)
        v=m["mean_subject_balanced_accuracy"]
        history.append({"epoch":epoch,"train_loss":loss_total/len(y),"validation_mean_subject_balanced_accuracy":v})
        print(f"{config['name']} epoch {epoch:02d}/{max_epochs}: val {v:.2%}, loss={loss_total/len(y):.3f}, {time.monotonic()-start:.1f}s",flush=True)
        if v>best+1e-9:
            best=v;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());stale=0
        else: stale+=1
        if stale>=patience:break
    model.load_state_dict(best_state)
    return model,{"config":config,"best_epoch":best_epoch,"trainable_parameters":sum(p.numel() for p in model.parameters()),"history":history,
                  "metrics":scores(yval,predict_proba(model,xval).argmax(1),gval)}


def spatial(x):
    return sosfiltfilt(butter(4,[8,30],btype="bandpass",fs=FS,output="sos"),x,axis=-1)


def ensemble_proba(models,x):
    return np.mean([predict_proba(m,x) for m in models],axis=0)


def calibrate(model,x,y,seed):
    """Fixed 5-step classifier-only adaptation; no use of run-12 labels."""
    m=copy.deepcopy(model)
    torch.manual_seed(seed)
    for p in m.parameters():p.requires_grad=False
    for p in m.classifier.parameters():p.requires_grad=True
    # Classifier-only fine tuning leaves spatial/temporal features and BN state frozen.
    m.eval();opt=torch.optim.AdamW(m.classifier.parameters(),lr=0.003,weight_decay=.001)
    xx=torch.from_numpy(x);yy=torch.from_numpy(y)
    for _ in range(5):
        opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(m(xx),yy);loss.backward();opt.step();m.constrain()
    return m


def calibration_evaluate(models,x,y,g,runs):
    yy=[];gp=[];base=[];personal=[];skips=[]
    for s in sorted(set(g)):
        a=(g==s)&np.isin(runs,[4,8]);t=(g==s)&(runs==12)
        if len(np.unique(y[a]))<2 or len(np.unique(y[t]))<2:
            skips.append(f"S{int(s):03d}");continue
        pp=ensemble_proba(models,x[t])
        adapted=[calibrate(m,x[a],y[a],int(s)+7) for m in models]
        pa=ensemble_proba(adapted,x[t])
        yy.extend(y[t]);gp.extend(g[t]);base.extend(pp.argmax(1));personal.extend(pa.argmax(1))
    if not yy:return {"excluded_participants":skips,"status":"no eligible run-12 test"}
    yy=np.array(yy);gp=np.array(gp)
    return {"excluded_participants":skips,"calibration_runs":[4,8],"evaluation_run":12,
            "uncalibrated":scores(yy,np.asarray(base),gp),"calibrated":scores(yy,np.asarray(personal),gp)}


def export_parameters(models,configs,path):
    """Portable JSON: all numeric weights, not executable pickle."""
    data={"format":"neuroai-eegnet-v1","version":"0.3.0","channels":list(CHANNELS),"samples":SAMPLES,
          "fs":FS,"input":"Preprocessed 21-channel normalized epochs (see eegnet_data.preprocess_epoch).",
          "models":[{"config":cfg,"weights":{k:v.detach().cpu().tolist() for k,v in m.state_dict().items()}}
                    for m,cfg in zip(models,configs)],"aggregation":"mean predicted probabilities","labels":{"0":"left","1":"right"}}
    Path(path).write_text(json.dumps(data,separators=(",",":"))+"\n")


def restore_parameters(path):
    data=json.loads(Path(path).read_text())
    if data["format"]!="neuroai-eegnet-v1" or data["channels"]!=list(CHANNELS):
        raise ValueError("Unsupported model format.")
    models=[]
    for item in data["models"]:
        model=model_from(item["config"])
        state={k:torch.tensor(v,dtype=model.state_dict()[k].dtype) for k,v in item["weights"].items()}
        model.load_state_dict(state,strict=True);model.eval();models.append(model)
    return models


def main():
    import mne
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data");p.add_argument("--output",default="reports/v0.3.0")
    p.add_argument("--epochs",type=int,default=28);p.add_argument("--patience",type=int,default=8)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--rebuild",action="store_true")
    args=p.parse_args()
    if args.epochs<1 or args.patience<1 or args.threads<1: p.error("Positive epochs, patience and threads required.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
    data=load_full(args.cache,args.rebuild)
    train=np.isin(data.groups,TRAIN);val=np.isin(data.groups,VALIDATION);test=np.isin(data.groups,TEST)
    assert np.all(train|val|test) and not np.any(train&val) and not np.any(val&test) and not np.any(train&test)
    print(f"Split: {train.sum()} training, {val.sum()} validation, {test.sum()} held-out trials",flush=True)
    x,y,g=data.x,data.y,data.groups
    # Classical reference fitted only on training people.
    baseline=make_pipeline(CSP(n_components=8,shrinkage=.1),LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto"))
    baseline.fit(spatial(x[train]),y[train])
    base_val=scores(y[val],baseline.predict(spatial(x[val])),g[val])
    print(f"CSP + LDA validation: {base_val['mean_subject_balanced_accuracy']:.2%}",flush=True)
    candidates={};models=[]
    for config in CONFIGS:
        model,result=train_model(config,x[train],y[train],g[train],x[val],y[val],g[val],args.epochs,args.patience)
        candidates[config["name"]]=result
        models.append(model)
    ens=scores(y[val],ensemble_proba(models,x[val]).argmax(1),g[val])
    candidates["ensemble"]={"metrics":ens}
    # Select on validation; holdout is never scored until this is fixed.
    choice=max(candidates,key=lambda k:candidates[k]["metrics"]["mean_subject_balanced_accuracy"])
    ix=list(range(len(models))) if choice=="ensemble" else [next(i for i,c in enumerate(CONFIGS) if c["name"]==choice)]
    selected=[models[i] for i in ix]
    selected_configs=[CONFIGS[i] for i in ix]
    print("Selected using validation only:",choice,flush=True)
    held=scores(y[test],ensemble_proba(selected,x[test]).argmax(1),g[test])
    base_test=scores(y[test],baseline.predict(spatial(x[test])),g[test])
    calibrated=calibration_evaluate(selected,x[test],y[test],g[test],data.runs[test])
    print(f"EEGNet independent holdout mean BA: {held['mean_subject_balanced_accuracy']:.2%}; CSP reference: {base_test['mean_subject_balanced_accuracy']:.2%}",flush=True)
    export_parameters(selected,selected_configs,dest/"model_parameters.json")
    restored=restore_parameters(dest/"model_parameters.json")
    np.testing.assert_array_equal(ensemble_proba(selected,x[test]).argmax(1),ensemble_proba(restored,x[test]).argmax(1))
    meta=data.metadata
    result={"version":"0.3.0","source":"REAL HUMAN EEG","dataset":meta["dataset"],
            "protocol":meta["protocol"],"participant_ids_attempted":list(range(1,110)),
            "train_subjects":list(TRAIN),"validation_subjects":list(VALIDATION),"test_subjects":list(TEST),
            "split_counts":{name:{"trials":int(mask.sum()),"participants_with_trials":len(set(g[mask])),
                                   "left":int((y[mask]==0).sum()),"right":int((y[mask]==1).sum())}
                            for name,mask in [("train",train),("validation",val),("test",test)]},
            "data_summary":{k:v for k,v in meta.items() if k not in ["run_counts","recordings"]},
            "versions":{"python":platform.python_version(),"torch":torch.__version__,"mne":mne.__version__,
                        "numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__},
            "training":{"max_epochs":args.epochs,"patience":args.patience,"threads":args.threads,
                        "selection":"max mean per-participant balanced accuracy on validation only; ensemble also considered",
                        "augmentation":"train-only random left-right channel mirror with label flip; small additive Gaussian noise",
                        "batch_size":128,"optimizer":"AdamW, cosine annealing to 1e-4"},
            "candidates":candidates,"selected_model":choice,"classical_validation":base_val,
            "holdout_eegnet":held,"holdout_csp":base_test,"personalized_run12":calibrated,
            "portable_predictions_verified":int(test.sum())}
    (dest/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    (dest/"data_manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    from .eegnet_report import render_report
    render_report(result,dest/"report.html")
    print("Saved:",dest/"metrics.json",flush=True)

if __name__=="__main__":main()
