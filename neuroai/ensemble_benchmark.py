"""v0.4.0 validation-only architecture and fusion search on EEGMMIDB."""
import argparse
import copy
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import sklearn
import torch
from torch import nn

from .ensemble import (build, filterbank, probabilities, choose_weights, export_bundle,
                       load_bundle, predict_bundle, MIRROR)
from .eegnet_benchmark import restore_parameters, scores
from .eegnet_data import load_full, TRAIN, VALIDATION, TEST

CONFIGS=[
    {"name":"fbc_12","kind":"fbc","spatial":12,"dropout":.35,"seed":42,"lr":.0015},
    {"name":"fbc_20","kind":"fbc","spatial":20,"dropout":.5,"seed":123,"lr":.001},
    {"name":"shallow_16","kind":"shallow","filters":16,"kernel":25,"dropout":.5,"seed":42,"lr":.001},
]


def train(config,x,y,g,vx,vy,vg,epochs,patience,channels=21,mirror=MIRROR):
    torch.manual_seed(config["seed"]);rng=np.random.default_rng(config["seed"])
    model=build(config,channels);opt=torch.optim.AdamW(model.parameters(),lr=config["lr"],weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.0001)
    count={s:int((g==s).sum()) for s in set(g)}
    ww=np.array([1/count[s] for s in g],np.float32);ww/=ww.mean()
    best=-1;stale=0;history=[]
    for epoch in range(1,epochs+1):
        start=time.monotonic();model.train();perm=rng.permutation(len(y));loss_total=0
        for i in range(0,len(y),128):
            ix=perm[i:i+128];a=torch.from_numpy(x[ix]);b=torch.from_numpy(y[ix].copy())
            mask=torch.rand(len(ix))<.5
            if mask.any():
                a[mask]=a[mask][:,:,mirror,:] if a.ndim==4 else a[mask][:,mirror,:]
                b[mask]=1-b[mask]
            opt.zero_grad(set_to_none=True)
            loss=(nn.functional.cross_entropy(model(a),b,reduction="none")*torch.from_numpy(ww[ix])).mean()
            loss.backward();opt.step()
            loss_total+=float(loss.detach())*len(ix)
        scheduler.step()
        val=scores(vy,probabilities(model,vx).argmax(1),vg)["mean_subject_balanced_accuracy"]
        history.append({"epoch":epoch,"train_loss":loss_total/len(y),"validation_mean_subject_balanced_accuracy":val})
        print(f"{config['name']} epoch {epoch}/{epochs}: val={val:.2%} loss={loss_total/len(y):.4f}, {time.monotonic()-start:.1f}s",flush=True)
        if val>best+1e-9:
            best=val;state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=patience:break
    model.load_state_dict(state)
    return model,{"config":config,"best_epoch":best_epoch,"history":history,
                  "trainable_parameters":sum(p.numel() for p in model.parameters()),
                  "metrics":scores(vy,probabilities(model,vx).argmax(1),vg)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v0.4.0")
    p.add_argument("--previous",default="benchmarks/v0.3.0/model_parameters.json")
    p.add_argument("--epochs",type=int,default=24);p.add_argument("--patience",type=int,default=7)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if min(args.epochs,args.patience,args.threads)<1:p.error("Positive training options required")
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    data=load_full(args.cache);x,y,g=data.x,data.y,data.groups
    tr,va,te=[np.isin(g,s) for s in (TRAIN,VALIDATION,TEST)]
    assert np.all(tr|va|te) and not np.any(tr&va) and not np.any(tr&te) and not np.any(va&te)
    print("Preparing fixed filter bank...",flush=True)
    ftrain,fval=filterbank(x[tr]),filterbank(x[va])
    configs=[{"kind":"eegnet",**json.loads(Path(args.previous).read_text())["models"][0]["config"]}]
    models=restore_parameters(args.previous)
    if len(models)!=1:raise ValueError("Expected frozen single-model v0.3 checkpoint")
    configs+=CONFIGS
    candidates={configs[0]["name"]:{"config":configs[0],"frozen":True,
                 "metrics":scores(y[va],probabilities(models[0],x[va]).argmax(1),g[va])}}
    val_preds=[probabilities(models[0],x[va])]
    for cfg in CONFIGS:
        a,b=(ftrain,fval) if cfg["kind"]=="fbc" else (x[tr],x[va])
        m,r=train(cfg,a,y[tr],g[tr],b,y[va],g[va],args.epochs,args.patience)
        models.append(m);candidates[cfg["name"]]=r
        val_preds.append(probabilities(m,b))
    w=choose_weights(val_preds,y[va],g[va]);names=[c["name"] for c in configs]
    print("Fixed validation-selected weights:",dict(zip(names,w)),flush=True)
    val=scores(y[va],sum(a*b for a,b in zip(w,val_preds)).argmax(1),g[va])
    # Only after all architecture, epoch and weight selections are fixed.
    # The historical holdout is now a regression benchmark, not an untouched test.
    del ftrain,fval
    ft=filterbank(x[te]);test_preds=[probabilities(m,ft if c["kind"]=="fbc" else x[te])
                                   for m,c in zip(models,configs)]
    new_prob=sum(a*b for a,b in zip(w,test_preds))
    regression=scores(y[te],new_prob.argmax(1),g[te])
    individual={c["name"]:scores(y[te],pred.argmax(1),g[te]) for c,pred in zip(configs,test_preds)}
    dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
    export_bundle(models,configs,w,dest/"model_parameters.json")
    restored=predict_bundle(load_bundle(dest/"model_parameters.json"),x[te])
    np.testing.assert_allclose(new_prob,restored,rtol=1e-5,atol=1e-6)
    np.testing.assert_array_equal(new_prob.argmax(1),restored.argmax(1))
    result={"version":"0.4.0","dataset":data.metadata["dataset"],"source":"REAL HUMAN EEG",
            "protocol":data.metadata["protocol"],
            "split_counts":{k:{"trials":int(m.sum()),"participants":len(set(g[m]))} for k,m in [("train",tr),("validation",va),("regression",te)]},
            "participants":{"train":list(TRAIN),"validation":list(VALIDATION),"regression":list(TEST)},
            "selection":"Select checkpoints and convex probability weights on validation only; simplex grid step 0.25",
            "regression_caveat":"The v0.3 holdout has already been publicly scored; this is NOT a new independent blind test.",
            "training":{"epochs":args.epochs,"patience":args.patience,"threads":args.threads,"batch_size":128,
                        "optimizer":"AdamW with cosine LR","augmentation":"train-only left/right mirror and label swap"},
            "versions":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__},
            "candidates":candidates,"selected_weights":dict(zip(names,w.tolist())),
            "selected_validation":val,"selected_regression":regression,"individual_regression":individual,
            "portable_predictions_verified":int(te.sum())}
    (dest/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"Selected validation {val['mean_subject_balanced_accuracy']:.2%}; regression {regression['mean_subject_balanced_accuracy']:.2%}",flush=True)

if __name__=="__main__":main()
