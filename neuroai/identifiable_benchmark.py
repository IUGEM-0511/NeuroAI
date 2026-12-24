"""BNCI 2a chronological, matched v5.8 correction comparators; offline only."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
from . import identifiable_ocular as io, spatial_ocular as so, spatial_ocular_benchmark as b, ocular_correction as oc, physio_ocular as po
from .delayed_intent_benchmark import lock
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
ARMS=io.ARMS
POLICY=dict(version="5.9.0",people=b.A2,source="BNCI 2a nm000139 v1.0.1, actual physical EOG",partitions="day1 each calibration condition 0:40 fit, 40:55 tune, 55:70 confirm, 70:85 risk selection, 85:100 risk confirmation; first 3 MI runs fit, 4 select, 5/6 confirm; day2 only held",
    few_shot="first 4/8/16/32 valid-in-recording-order ocular and pooled rest windows for coefficient and confidence fit only; same untouched tuning/confirmation budget, not total calibration burden",
    arms=ARMS,risk="unchanged v5.8 per-direction correct/incorrect and every negative category window; strict added correct on both historical risk splits; raw fallback; not live policy",
    calibration="historical instructed ocular vs instructed rest, not exact blink truth; confidence discrimination and regression reliability separately confirmed; learned arm omits rhythm bound for ablation, both retain energy limit",
    replay="same v5.8 held donor/recipient ordering and 15% energy cap; not natural simultaneous observation")
def calibration(r,names,fs,budget=None):
    def part(k,a,z):
        i=np.flatnonzero(r["kind"]==k);i=i[int(a*len(i)):int(z*len(i))];return r["x"][i],r["e"][i]
    def rest(a,z):
        # Interleave rest conditions to ensure few-shot includes both.
        q=[part(k,a,z) for k in ("eo","ec")];order=sorted([(j,i) for i,v in enumerate(q) for j in range(len(v[0]))])
        return tuple(np.stack([q[i][k][j] for j,i in order]) for k in range(2))
    a,c=part("ocular",0,.4),rest(0,.4)
    if budget is not None:
        def take(v):
            idx=np.flatnonzero(oc.valid(*v))[:budget];return tuple(q[idx] for q in v)
        a,c=take(a),take(c)
    return io.IdentifiableOcular(names,fs).fit(a,c,part("ocular",.4,.55),rest(.4,.55),part("ocular",.55,.7),rest(.55,.7))
def process(r,old,new):
    data={k:[] for k in (*ARMS,"valid","stats","lap","coupling_ant","coupling_motor")}
    for i in range(0,len(r["y"]),64):
        x=r["x"][i:i+64];e=r["e"][i:i+64];a,_,s=old.apply(x,e);aa,q,ss=new.apply(x,e);a.update(aa)
        data["valid"].append(q);data["stats"].append(dict(ss,load=s["load"]))
        for k,v in a.items():data[k].append(so.eeg_features(v,new.names,new.fs))
        data["lap"].append({k:so.local_log_power(v,new.names,new.fs) for k,v in a.items()})
        for name,mask in (("coupling_ant",old.prior==1),("coupling_motor",old.prior<=.4)):
            v={}
            for k,z in a.items():
                u=np.full(len(x),np.nan)
                if q.any() and mask.any():u[q]=so.coupling(z[q],e[q],new.fs,mask)
                v[k]=u
            data[name].append(v)
    res={k:np.concatenate(data[k]) for k in (*ARMS,"valid")}
    for k in ("stats","lap","coupling_ant","coupling_motor"):res[k]={j:np.concatenate([v[j] for v in data[k]]) for j in data[k][0]}
    return dict({k:v for k,v in r.items() if k not in ("x","e")},**res)
def heads(r):
    q=(r["y"]>=0)&np.logical_and.reduce([np.isfinite(r[k]).all(1) for k in ARMS]);y=np.where(r["y"][q]>2,0,r["y"][q]);out={}
    for k in ARMS:
        s=StandardScaler().fit(r[k][q]);m=LogisticRegression(C=.1,class_weight="balanced",max_iter=500,random_state=0).fit(s.transform(r[k][q]),y);out[k]=(s,m)
    return out
def scores(r,models):
    q=np.logical_and.reduce([np.isfinite(r[k]).all(1) for k in ARMS]);out={}
    for k,(s,m) in models.items():
        z=np.full((len(q),3),np.nan);z[q]=m.predict_proba(s.transform(r[k][q]));out[k]=z
    return out
def replay(r,old,new):
    q=oc.valid(r["x"],r["e"]);load=np.full(len(q),np.nan);load[q]=po.rms_log(r["e"][q],new.fs)
    if old.base.low is None:return dict(valid=0)
    k1=np.flatnonzero(q&(r["kind"]=="hand")&(load<=old.base.low));k2=np.flatnonzero(q&(r["kind"]=="ocular")&(load>=old.base.high))
    k=min(100,len(k1),len(k2));lo=k1[:k];hi=k2[:k]
    if not k:return dict(valid=0)
    x=r["x"][lo];e=r["e"][lo];d=oc.predictor(r["x"][hi],new.fs);u=oc.center(r["e"][hi])
    fac=np.minimum(1,np.sqrt(.15*so.centered_energy(x)/np.maximum(np.sum(d*d,(1,2)),1e-12)));mix=x+d*fac[:,None,None];ee=e+u*fac[:,None,None]
    arms,_,_=old.apply(mix,ee);a,_,_=new.apply(mix,ee);arms.update(a);q=oc.valid(mix,ee)
    vals={};ref=po.car(x,True);lr=np.einsum("lc,nct->nlt",new.lap,x)
    for name,z in arms.items():
        delta=z-x;ld=np.einsum("lc,nct->nlt",new.lap,delta)
        v=np.sqrt(np.sum(oc.center(po.car(delta,True))**2,(1,2))/np.maximum(so.centered_energy(ref),1e-12))
        vals[name]={n:float(np.median(a[q])) if q.any() else None for n,a in (("waveform",v),("mu",po.band_delta(lr,ld,new.fs,8,13,False)),("beta",po.band_delta(lr,ld,new.fs,13,30,False)))}
    return dict(pairs=k,valid=int(q.sum()),metric=vals)
def run(out,people=None,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    for p in people or b.A2:
        r,n,fs,sha=b.a2_record(p,1,prepare);old=b.train_calibration(r,n,fs);new=calibration(r,n,fs)
        few={str(k):calibration(r,n,fs,k).meta for k in (4,8,16,32)}
        h=process(r,old,new);del r
        fit=(h["run"]>=3)&(h["run"]<=5);sel=h["run"]==6;hold=h["run"]>=7
        for k in ("eo","ec","ocular"):
            i=np.flatnonzero(h["kind"]==k);a=int(.7*len(i));z=int(.85*len(i));fit[i[:a]]=True;sel[i[a:z]]=True;hold[i[z:]]=True
        f,s,c=[b.split_proc(h,q) for q in (fit,sel,hold)];m=heads(f);ref=b.template(f);opts=product(("raw","fixed","spatial","identifiable"),repeat=2)
        pair,choices=b.choose(s,scores(s,m),ref,opts);accepted,confirm=b.choose(c,scores(c,m),ref,(pair,))
        lock(out/f"a2-{p}-history.json",dict(source=sha,calibration=new.meta,few_shot=few,choice=pair,accepted=accepted,selection=choices,confirmation=confirm))
        del h,f,s,c
        r,nn,ff,held=b.a2_record(p,2,prepare)
        if nn!=n or ff!=fs:raise ValueError("Held montage")
        h=process(r,old,new);rep=replay(r,old,new);del r
        sc=scores(h,m);z,v=b.route(h,sc,accepted);metrics={k:b.metrics(h,a) for k,a in sc.items()};metrics["selected"]=b.metrics(h,z)
        w={k:b.witness_metrics(h,k,ref) for k in ARMS};w["selected"]=b.witness_metrics(h,v,ref)
        q=h["valid"];st=h["stats"];maxima={k:float(np.max(st[k])) for k in io.KEYS}
        failure=int(np.logical_or.reduce([st[k]>cap+1e-9 for k,cap in zip(io.KEYS,(.10,.075,.10,.075,.25))]).sum())
        diag={}
        for key,mask in (("ocular",q&(h["kind"]=="ocular")),("high_hand",q&(h["kind"]=="hand")&(st["load"]>=.5)),("rest",q&np.isin(h["kind"],["eo","ec"]))):
            diag[key]=dict(windows=int(mask.sum()),active=int((mask&st["active"]).sum()),**{k:{a:float(np.nanmedian(val[mask])) if np.isfinite(val[mask]).any() else None for a,val in h[k].items()} for k in ("coupling_ant","coupling_motor")})
        res=dict(source=held,metrics=metrics,witness=w,windows=len(q),valid=int(q.sum()),active=int(st["active"].sum()),bound_fail=failure,maxima=maxima,strata=diag,route=accepted,replay=rep)
        lock(out/f"a2-{p}-held.json",res)
        print("HELD",p,"ready",new.meta["ready"],"active",res["active"],"correct",metrics["identifiable"]["correct"],"route",accepted,"replay",rep["valid"],"bound",failure,flush=True)
        cache=Path("data/identifiable_v59/features");cache.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache/f"a2-{p}-held.npz",**{k:v for k,v in h.items() if not isinstance(v,dict)},**{f"{k}_{j}":v for k,d in h.items() if isinstance(d,dict) for j,v in d.items()})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.9.0"));p.add_argument("--people",type=int,nargs="+");p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.people,a.prepare)
