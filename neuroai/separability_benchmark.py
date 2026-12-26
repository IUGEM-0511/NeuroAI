"""Offline v6.4 experiment using pinned v6.3 replay and unseen SSVEP task."""
import argparse,json
from pathlib import Path
import numpy as np
from . import separability as sp, active_ocular_benchmark as v63
from . import active_ocular as ac, source_demix_benchmark as prev, source_demix_data as data
from . import spatial_ocular_benchmark as sb, counterfactual_benchmark as risk
from . import typed_ocular_benchmark as old, spatial_ocular as so
from .delayed_intent_benchmark import lock
sub=ac.take
THRESHOLDS=(.55,.65,.75)
POLICY=dict(version="6.4.0",release=False,cohort=v63.POLICY,
    witness="Raw local Laplacian absolute Mu/Beta, lateral contrast, bilateral mean. Select same-sign standardized contrasts >=.05 in disjoint historical subparts. Separate motion vs all negative tasks and right vs left. No independent sensor or causal claim.",
    route="All six arms x three witness thresholds, raw abstentions only; pick strict paired-risk gain on routing tune; same choice must pass independent check. Freeze before later-date data. Fixed .65 diagnostic arm held irrespective of history promotion.",
    attribution="Exact multinomial log-odds decomposition of changed EEG features relative to true task class for new false/wrong commands; no source causation. Matched same-task pairs cross-tab distance change vs correctness; replay, not fresh independent MI cohort.",
    ssvep="New pinned nm000310 v1.0.1 SSVEP task, sub-1/ses-0 and sub-2/ses-2 by source metadata, no MI. Frozen Eye models 2 and 4; not verified identity matched. No optical event or H/V source labels, never treated as clean.",
    design="Randomized factorial protocol proposal only, no human collection or runtime promotion.")
def evaluate(v,s,w,arms):
    return {f"{k}:{t}":risk.Run.compare(v,s["raw"],sp.guard(s["raw"],s[k],w,t)) for k in arms for t in THRESHOLDS}
def choose(st,w,t,c):
    def run(r):
        v,s,_,_=st.process(r);p=w.predict(sp.local_features(r,st.names,st.fs))
        return evaluate(v,s,p,v63.ARMS)
    tune=run(t);eligible=[k for k,m in tune.items() if m["pass_risk"]]
    proposed=max(eligible,key=lambda k:sum(tune[k]["metrics"]["correct"])) if eligible else "raw"
    check=run(c)
    route=proposed if proposed!="raw" and check[proposed]["pass_risk"] else "raw"
    return route,dict(proposed=proposed,route=route,tune=tune,check=check)
def apply(raw,s,w,route):
    if route=="raw":return raw.copy()
    k,t=route.split(":");return sp.guard(raw,s[k],w,float(t))
def held(st,w,r,route,source,checkpoint,out,stem):
    with np.load(checkpoint,allow_pickle=False) as a:
        v={k:a[k] for k in ("y","trial","phase","kind","opt","valid","ocular_load")}
        for k in ("y","trial","phase","kind","opt"):
            if not np.array_equal(r[k],v[k]):raise ValueError(f"checkpoint row mismatch {k}")
        # Validate raw scored data identity independently of prior correction.
        f0=so.eeg_features(r["x"],st.names,st.fs)
        if not np.allclose(f0,a["feature_raw"],equal_nan=True,rtol=1e-6,atol=1e-6):raise ValueError("raw source features mismatch")
        raw=v63.raw_predict(st.head,st.scale,f0)
        if not np.allclose(raw,a["score_raw"],equal_nan=True,rtol=1e-5,atol=1e-6):raise ValueError("raw score mismatch")
        s={k:a[f"score_{k}"] for k in ("raw",*v63.ARMS)}
        local=sp.local_features(r,st.names,st.fs);p=w.predict(local)
        result=dict(source=source,valid=int(v["valid"].sum()),windows=len(raw),route=route,
                    pairs={},attribution={},metrics={},negatives={},witness=dict(available=int(np.isfinite(p).all(1).sum()),held_effect=(lambda z:z.tolist() if z is not None else None)(sp.effect(local,r,st.template.cutoff,st.optical))))
        scores=dict(raw=raw,selected=apply(raw,s,p,route))
        for k in v63.ARMS:
            f=f0.copy();f[a[f"rows_{k}"]]=a[f"feature_{k}"]
            result["pairs"][k]=sp.pair_decisions(f0,f,a["matched_pairs"],v["y"],raw,s[k])
            result["attribution"][k]=sp.attribute(f0,f,raw,s[k],v["y"],v["valid"],st.head,st.scale,st.names)
            scores[k]=s[k];scores[k+"_guard"]=sp.guard(raw,s[k],p,.65)
        for k,z in scores.items():
            result["metrics"][k]=risk.Run.compare(v,raw,z)
            cmd=old.commands(z);base=old.commands(raw)
            result["negatives"][k]={str(j):dict(n=int((v["valid"]&(v["y"]==0)&(v["kind"]==j)).sum()),false=int((v["valid"]&(v["y"]==0)&(v["kind"]==j)&(cmd>0)).sum()),new=int((v["valid"]&(v["y"]==0)&(v["kind"]==j)&(cmd>0)&(cmd!=base)).sum())) for j in np.unique(v["kind"][v["y"]==0])}
        lock(out/f"{stem}-held.json",result)
        np.savez_compressed(out/f"{stem}-witness.npz",**v,local_features=local,witness=p,**{f"score_{k}":z for k,z in scores.items()})
    print("HELD",stem,result["valid"],route,"stable",w.meta["stable"],"raw",result["metrics"]["raw"]["metrics"]["correct"],"selected",result["metrics"]["selected"]["metrics"]["correct"],flush=True)
def ssvep(st,w,route,root,out,stem,prepare=False):
    from . import separability_data as extra
    for p,day in ((1,0),(2,2)):
        r,source=extra.ssvep(p,day,root,prepare)
        v,s,_,_=st.process(r);p0=w.predict(sp.local_features(r,st.names,st.fs))
        scores=dict(raw=s["raw"],selected=apply(s["raw"],s,p0,route))
        for k in v63.ARMS:
            scores[k]=s[k];scores[k+"_guard"]=sp.guard(s["raw"],s[k],p0)
        result=dict(source=source,valid=int(v["valid"].sum()),windows=len(v["y"]),route=route,metrics={k:risk.Run.compare(v,s["raw"],z) for k,z in scores.items()})
        lock(out/f"{stem}-ssvep-{p}-{day}.json",result)
        print("SSVEP",stem,p,day,result["valid"],flush=True)
def run(domain,people,out,base,root,prepare=False):
    for p in people:
        stem=f"{domain}-{p}"
        existing=(out/f"{stem}-held.json").exists()
        extra_pending=domain=="eye" and p in (2,4) and not all((out/f"{stem}-ssvep-{i}-{j}.json").exists() for i,j in ((1,0),(2,2)))
        if existing and not extra_pending:continue
        if domain=="bnci":
            r,names,fs,src=sb.a2_record(p,1,prepare)
            r=prev.bnci_rows(r);f,t,c=v63.split_cal(r);m=prev.motor_parts(r);m=sub(m,m["y"]>=0)
            a,b=sub(m,m["run"]<=4),sub(m,m["run"]==5)
            st=v63.Study(names,fs,False).fit(sub(m,m["run"]<=5),a,b,f,t,c)
            w=sp.Witness(names,fs,False).fit(a,b,st.template.cutoff)
            d=sp.diagnostics(f,t,c,fs,False,2,False)
            route,hist=choose(st,w,sub(m,m["run"]==6),sub(m,m["run"]>=7))
            lock(out/f"{stem}-freeze.json",dict(source=src,diagnostics=d,witness=w.meta,route=hist))
            del r,m,a,b,f,t,c
            r,n,fs2,src2=sb.a2_record(p,2,prepare)
            if n!=names or fs2!=fs:raise ValueError("montage")
            r=prev.motor_parts(prev.bnci_rows(r));r=sub(r,r["y"]>=0)
        else:
            m,f,src=data.eye_record(p,1,prepare);h,b,src1=data.eye_record(p,2,prepare)
            if src1["date"]<=src["date"]:raise ValueError("history order")
            b10,b20=[h["start"][h["trial"]>=i].min() for i in (10,20)]
            t=sub(b,(b["trial"]<9)&(b["start"]+1<=b10))
            c=sub(b,(b["trial"]>=9)&(b["trial"]<19)&(b["start"]>=b10)&(b["start"]+1<=b20))
            f,t,c=[risk.cal_group(a,True) for a in (f,t,c)]
            a=sub(h,h["trial"]<20);names=data.eye.NAMES;fs=250
            st=v63.Study(names,fs,True).fit(m,m,a,f,t,c)
            w=sp.Witness(names,fs,True).fit(m,a,st.template.cutoff)
            d=sp.diagnostics(f,t,c,fs,True,1,True)
            route,hist=choose(st,w,sub(h,(h["trial"]>=20)&(h["trial"]<30)),sub(h,h["trial"]>=30))
            lock(out/f"{stem}-freeze.json",dict(source=[src,src1],diagnostics=d,witness=w.meta,route=hist))
            del h,m,a,b,f,t,c
            r,_,src2=data.eye_record(p,3,prepare)
            if src2["date"]<=src1["date"]:raise ValueError("held order")
        if not existing:held(st,w,r,route,src2,base/f"{stem}-checkpoint.npz",out,stem)
        if domain=="eye" and p in (2,4):ssvep(st,w,route,root,out,stem,prepare)
def kobler(out,root):
    from . import typed_spatial_demo as demo, identifiable_calibration_demo as source
    def arrange(rows):
        r=demo.combine(rows);return dict(r,group=np.concatenate([np.full(len(v[2]["opt"]),v[0]) for v in rows]))
    f,t,c=map(arrange,source.split(demo.record(root,"train")))
    d=sp.diagnostics(f,t,c,demo.FS,True,2,False)
    lock(out/"kobler-freeze.json",dict(source=source.POLICY,diagnostics=d))
    h=arrange(demo.record(root,"test"));outcome={}
    for k in (1,2,3):
        coef=ac.transfer_fit(f,ac.reliable_groups(f,k),demo.FS)
        outcome[sp.TYPES[k]]=ac.transfer_evidence(h,k,coef,demo.FS)
    lock(out/"kobler-held.json",dict(source=source.POLICY,transfer=outcome))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--study",choices=("eye","bnci","kobler"),required=True);p.add_argument("--people",type=int,nargs="+")
    p.add_argument("--report",type=Path,default=Path("reports/v6.4.0"));p.add_argument("--base",type=Path,default=Path("reports/v6.3.0"))
    p.add_argument("--root",type=Path,default=Path("data/separability_v64"));p.add_argument("--kobler-root",type=Path);p.add_argument("--prepare",action="store_true")
    a=p.parse_args();a.report.mkdir(parents=True,exist_ok=True);lock(a.report/"protocol.json",POLICY)
    if a.study=="kobler":kobler(a.report,a.kobler_root)
    else:run(a.study,a.people or ([2,4,5,14,15,16,17,18,23] if a.study=="eye" else v63.POLICY["bnci_replay"]),a.report,a.base,a.root,a.prepare)
