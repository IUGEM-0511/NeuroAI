"""Date-disjoint calibration/monitor/test; historical-only decision freeze.
All motor labels, thresholds and risk comparisons are offline diagnostics.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from . import (stability as st,stability_data as data,personal_reliability as pr,
    personal_reliability_benchmark as prev,personal_reliability_data as pd,
    evidence_reliability as er,independent_intent as ii)
POLICY=dict(version="8.0.0",historical=dict(sit=pd.NEW_SIT,forenzo=pd.NEW_FORENZO,cmx=pd.NEW_CMX),
    new=data.PEOPLE,train="first session; historical Triana runs 0-1; historical Forenzo LR date 1 run 0",
    monitor="second session, 5 effect-anchor + 10 separate validation whole trials per class; historical Triana run 2 and Forenzo LR date1 run1 (not dates)",
    test="third session; historical Triana runs 3+; historical Forenzo LR date2",
    budgets=st.BUDGETS,monitor_budget=st.MONITOR,anchor_budget=st.ANCHOR,selection="sequential first monitoring pass; shared fallback; monitor labels charged; probabilities from training-only cross-fit; no later labels",
    thresholds="historical zero new false motor windows versus legacy, minimum 12 valid nonmotor candidates from >=2 people; no netting; no command authorization",
    limits="blocked tasks or different stimuli, no strict same-stimulus randomization; no continuous real-world negative followup; offline only")

def partition(r):
    dom=r["domain"][0]
    if dom=="sit":m=r["run"];a,b,c=m<2,m==2,m>=3
    elif dom=="forenzo":
        s=r["session"];u=r["run"];a,b,c=(s==1)&(u==0),(s==1)&(u==1),s==2
    elif dom in ("forenzo2d","cmx"):
        s=r["session"];a,b,c=s==1,s==2,s==3
    else:raise ValueError("unknown protocol")
    if not (a|b|c).all() or not a.any() or not b.any() or not c.any():raise ValueError("missing phase")
    return tuple(ii.subset(r,q) for q in (a,b,c))

def label_counts(y,labels,legacy):
    y=np.asarray(y);labels=np.asarray(labels,bool);legacy=np.asarray(legacy,bool)
    return dict(positive=int((y==1).sum()),negative=int((y==0).sum()),
      accepted_positive=int((labels&(y==1)).sum()),accepted_negative=int((labels&(y==0)).sum()),
      newly_positive=int((labels&~legacy&(y==1)).sum()),newly_negative=int((labels&~legacy&(y==0)).sum()),
      lost_positive=int((~labels&legacy&(y==1)).sum()),removed_negative=int((~labels&legacy&(y==0)).sum()))

def choose_additive(parts):
    vals=np.concatenate([a["scores"]["adaptive"] for a in parts]);y=np.concatenate([a["r"]["y"] for a in parts])
    old=np.concatenate([a["legacy"] for a in parts]);ids=np.concatenate([er.keys(a["r"]) for a in parts])
    support=(~old)&np.isfinite(vals)&(y==0)
    if support.sum()<12 or len(set(ids[support]))<2:return None,[]
    grid=[]
    for cut in (.50,.60,.70,.80,.85,.90,.95,.97,.99,.995):
        z=(~old)&np.isfinite(vals)&(vals>=cut)
        grid.append(dict(cut=cut,new_positive=int((z&(y==1)).sum()),new_negative=int((z&(y==0)).sum())))
    feasible=[r for r in grid if r["new_negative"]==0 and r["new_positive"]>0]
    return (max(feasible,key=lambda r:(r["new_positive"],r["cut"])) if feasible else None),grid

def matched_targets(r,scores):
    """Equal target contrasts within one later date; block identity remains confounded."""
    if "target" not in r:return {}
    out={}
    for positive in ("MI","MIOSA"):
        out[positive]={}
        for k,v in scores.items():
            z=[]
            for target in np.unique(r["target"]):
                q=(r["target"]==target)&np.isin(r["task"],[positive,"OSA"])&np.isfinite(v)
                if min((q&(r["y"]==0)).sum(),(q&(r["y"]==1)).sum())>=3:z.append(float(roc_auc_score(r["y"][q],v[q])))
            out[positive][k]=dict(auc=float(np.mean(z)) if z else None,targets=len(z))
    return out

def one(r,models,heads):
    a,b,c=partition(r);st.check_three(a,b,c)
    base=models[3];profile,info=st.selection(a,b,base);x=base.vectors(a);z=base.vectors(c)
    ae,_,_,_=st.monitor_partition(b,base);prior=np.r_[base.coef,base.bias];plain=st.Profile(prior);scores={"shared":plain.score(z),"adaptive":profile.score(z,info["calibrated"])}
    fixed={};monitor_scores={"shared":plain.score(base.vectors(b)),"adaptive":profile.score(base.vectors(b),info["calibrated"])}
    for k in st.BUDGETS:
        fixed[str(k)]={}
        for mode in st.MODES:
            p,m=st.fit_profile(a,x,prior,k,mode,ae)
            name=f"{mode}_{k}";fixed[str(k)][mode]=m
            # Explicit fallback on missing exact budget, never silent local fitting.
            h=plain if p is None else p
            scores[name]=h.score(z,False);scores[name+"_cal"]=h.score(z,True)
    # Same physical data and budget for nuisance/metadata/preamble and shuffled controls.
    ctrl=pr.fit_person(a,c,models,heads,10)
    scores.update({k:ctrl["controls"][k] for k in ("metadata","pre","shuffle")})
    scores["v79_spatial10"]=ctrl["personal"]
    v78_rank,v78_counter,v78_personal=prev.legacy_v78(a,c,models,heads)
    scores["v78_spatial"]=v78_personal
    legacy=models[0].route(c)[0]==1;candidate=ctrl["candidate"]
    counters={}
    # Diagnostic earlier fixed 10 per class: identical held subjects and records.
    # The second-date scores are for audit, not threshold selection.
    for name,rows,v in (("monitor",b,pr.fit_person(a,b,models,heads,10)),("test",c,ctrl)):
        counters[name]=dict(candidate=prev.suppression(rows,v["candidate"],v),all_paired=prev.suppression(rows,np.ones(len(rows["y"]),bool),v))
    chosen_budget=info["selected_budget"]
    # In every phase, compare class-specific independent counter behavior whether
    # or not the spatial profile was admitted. No task label enters inference.
    diag=dict(selection=info,fixed=fixed,date_agreement=st.audit_effect(a,b,c,base,chosen_budget or 5),
        counters=counters,matched_target=matched_targets(c,scores),monitor_metrics={k:st.metrics(b,v) for k,v in monitor_scores.items()},
        dates=dict(train=np.unique(a["session"]).tolist(),monitor=np.unique(b["session"]).tolist(),test=np.unique(c["session"]).tolist()),
        windows=dict(train=len(a["y"]),monitor=len(b["y"]),test=len(c["y"])),
        physical=dict(train=int(np.isfinite(a["power"]).all((1,2)).sum()),monitor=int(np.isfinite(b["power"]).all((1,2)).sum()),test=int(np.isfinite(c["power"]).all((1,2)).sum())))
    return dict(r=c,legacy=legacy,scores=scores,diag=diag,candidate=candidate,v79_local=ctrl,
                v78_rank=v78_rank,v78_counter=v78_counter)

def parts(r,models,heads):return [one(ii.subset(r,r["person"]==p),models,heads) for p in np.unique(r["person"])]

def summarize(parts,choice,v79_choice):
    totals={};per={};metric_values={};matched={};modes={};cal_cost=[];new=[]
    for a in parts:
        r=a["r"];y=r["y"];old=a["legacy"];key=str(er.keys(r)[0]);scores=a["scores"]
        z=scores["adaptive"];added=np.zeros(len(y),bool) if choice is None else (~old)&np.isfinite(z)&(z>=choice["cut"])
        v79=pr.apply(a["candidate"],a["v79_local"]["rank"],a["v79_local"]["local_counter"],v79_choice)
        routes=dict(legacy=old,adaptive_direct=np.isfinite(z)&(z>=.5),shared_direct=np.isfinite(scores["shared"])&(scores["shared"]>=.5),
                    adaptive_additive=old|added,v79_fixed10=old|v79)
        metrics={k:st.metrics(r,s) for k,s in scores.items()}
        counts={k:label_counts(y,v,old) for k,v in routes.items()}
        for k,x in counts.items():
            if k not in totals:totals[k]={s:0 for s in x}
            for s,c in x.items():totals[k][s]+=c
        for k,x in metrics.items():
            if x["auc"] is not None:metric_values.setdefault(k,[]).append(x)
        d=a["diag"];d["metrics"]=metrics;d["window_routes"]=counts
        for cond,v in d["matched_target"].items():
            for k,m in v.items():
                if m["auc"] is not None:matched.setdefault(cond,{}).setdefault(k,[]).append(m["auc"])
        # Cost counts all attempted labels, including failed/unavailable trial slots.
        t=d["selection"];cal_cost.append(sum(t["train_spent"])+sum(t["monitor_annotated"])+sum(t["anchor_annotated"]))
        m=f'{t["selected_mode"]}:{t["selected_budget"]}';modes[m]=modes.get(m,0)+1
        per[key]=d
        new.append((y,added,old))
    summary={k:{**{s:float(np.mean([x[s] for x in v])) for s in ("auc","brier","log_loss","false_positive","recall")},"people":len(v)} for k,v in metric_values.items()}
    return dict(people=len(parts),selection=modes,mean_total_labels=float(np.mean(cal_cost)),costs=cal_cost,metrics=summary,matched_target={c:{k:dict(auc=float(np.mean(z)),people=len(z)) for k,z in v.items()} for c,v in matched.items()},routes=totals,per_person=per)
def main(out,root):
    from .independent_intent_benchmark import write
    models,heads,fit,prior=prev.frozen();old=json.loads(Path("reports/v7.9.0/freeze.json").read_text())
    if prior!=old["prior"]:raise ValueError("v7.9 frozen priors mismatch")
    historical={d:parts(pd.load(pd.ROOT,d)[0],models,heads) for d in ("sit","forenzo","cmx")}
    dev=[a for v in historical.values() for a in v];ids=set().union(*(set(er.keys(a["r"])) for a in dev))
    if fit&ids:raise ValueError("historical leakage")
    choice,grid=choose_additive(dev)
    v79choice=old["choices"]["10"]["local_counter"]
    write(out/"freeze.json",dict(policy=POLICY,prior=prior,adaptive_threshold=choice,grid=grid,v79_fixed10=v79choice))
    # Load final independently recorded participants only after rule freeze.
    new={};records={}
    for d in data.PEOPLE:
        r,meta=data.load(d,root)
        family=set(er.keys(r))|{k.replace("forenzo2d:","forenzo:") for k in er.keys(r)}
        if family&(fit|ids):raise ValueError("new participant overlapped")
        new[d]=parts(r,models,heads);records[d]=meta
    report=dict(policy=POLICY,cutoff=choice,grid=grid,historical={k:summarize(a,choice,v79choice) for k,a in historical.items()},
        held={k:summarize(a,choice,v79choice) for k,a in new.items()},combined=summarize([a for z in new.values() for a in z],choice,v79choice),records=records,
        gate=dict(qualified=False,reason="Blocked tasks, stimuli not identical across randomized trials; no continuous nonmotor safety evidence."),risk=dict(evaluated=False,new_commands=0))
    write(out/"report.json",report)
    print("cutoff",choice,flush=True)
    for k,v in report["held"].items():
        print(k,v["selection"],v["mean_total_labels"],v["routes"],flush=True)
        print(k,{n:(round(m["auc"],3),round(m["brier"],3),m["people"]) for n,m in v["metrics"].items()},flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("reports/v8.0.0"));p.add_argument("--root",type=Path,default=data.ROOT);a=p.parse_args();main(a.out,a.root)
