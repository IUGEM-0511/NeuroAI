"""v6.2 matched offline counterfactual-proxy experiment, private results only."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import counterfactual as cf, source_demix_benchmark as prev, source_demix_data as data
from . import ocular_correction as oc, spatial_ocular as so, spatial_ocular_benchmark as sb
from . import typed_spatial_demo as demo, identifiable_calibration_demo as source, typed_ocular as typed, identifiable_ocular as io
from . import typed_ocular_benchmark as old
from .delayed_intent_benchmark import lock

POLICY=dict(version="6.2.0",eye_fresh=[18,23],eye_reanalysis=[14,15,16,17],bnci_reanalysis=[2,3,5,6,8,9],
    split="Eye day 1 labelled motor fit and negative-task ocular calibration; day 2 independently split by trial into tune and confirmation; day 3 held. BNCI day 1 first three imagery runs train, fourth tune, last two confirm. Day 2 held. Ocular calibration chronologically disjoint 40/30/30 percent, one representative per four-second block; optical calibration one per source trial.",
    template="Earlier low EOG and optical-good quiet MI when available, low EOG proxy otherwise; separate Mu/Beta normalized covariances per trial by label; two chronology halves stability threshold 0.60; union of stable left and right axes; no held label in correction. Protected-arm exact subtraction only, fail closed.",
    sufficiency="8/16/32/64 fit groups, first passing tune only, independent confirmation once; at least 8 groups each in tune/check and quiet controls; >=2% median predictive reduction, >=75% groups positive, <=10% median quiet subtraction cost. Type gate uses margin .20, per competing class trial-level all-window errors, alpha .05/9 and upper <=.10; exact binomial assumes independent trials, not operational safety.",
    risk="Fixed v6.1 decoder and thresholds; rescue raw abstentions only, no existing command changes; classwise strict total gain and no new false task windows or wrong direction trials on tuning and independently confirmation; additionally no newly wrong direction windows; raw if inadequate; no runtime change.",
    truth="Natural overlap = independently tracked event during cued MI. Not exact unobserved clean waveform or exact onset, blink proxy optical tracking loss. Eye-only proxy non-imagery intervals; BNCI instructed mixed ocular blocks, low/high EOG during MI not type labels. Constructed overlap uses measured low-band held ocular EEG/EOG added to low-load held MI, not natural or causal ground truth.",
    release=False)
ARMS=("raw","generic","temporal","joint","protected_generic","protected_temporal","protected_joint")
ROUTES=("protected_generic","protected_temporal","protected_joint")
sub=prev.sub
def cal_group(r,optical):
    group=r["trial"] if optical else r["run"]*100000+np.floor(r["start"]/(4*250)).astype(int)
    return dict(r,group=group)
def pooled(r):
    return dict(r,opt=np.where(r["opt"]>0,1,r["opt"]))
class Run:
    def __init__(self,names,fs,optical):
        self.names=names;self.fs=fs;self.optical=optical
        self.prev=prev.MotorRun(names,fs);self.template=cf.MotorProtection(names,fs);self.ladder=cf.CalibrationLadder(fs)
    def fit(self,m,f,t,c):
        self.prev.fit(f,t,c,kinds=(1,2,3) if self.optical else (1,),physical_unlabeled=not self.optical)
        self.template.fit(m,self.optical)
        parts=[cal_group(r,self.optical) for r in (f,t,c)]
        if not self.optical:
            # A chronological cut may bisect a four-second block. Drop the
            # entire boundary group from every partition before adequacy.
            ids=[set(r["group"]) for r in parts]
            shared=(ids[0]&ids[1])|(ids[0]&ids[2])|(ids[1]&ids[2])
            parts=[sub(r,~np.isin(r["group"],list(shared))) for r in parts]
        self.ladder.fit(*map(pooled,parts),1)
        self.type_ladder=cf.CalibrationLadder(self.fs)
        if self.optical:
            for k in cf.TYPES:self.type_ladder.fit(*parts,k)
        feat=so.eeg_features(m["x"],self.names,self.fs);q=np.isfinite(feat).all(1)&(m["y"]>=0)
        self.scale=StandardScaler().fit(feat[q]);self.head=LogisticRegression(C=.1,class_weight="balanced",max_iter=500,random_state=0).fit(self.scale.transform(feat[q]),m["y"][q])
        return self
    def signals(self,r):
        x,e=r["x"],r["e"];base=self.prev
        g=base.generic.apply(x,e)[0]["identifiable"]
        p,_=base.model.apply(prev.data_cal(r),"physical",known=self.optical)
        j,_=base.model.apply(prev.data_cal(r),"joint")
        arms=dict(raw=x,generic=g,temporal=p,joint=j)
        for k in ("generic","temporal","joint"):
            if self.optical and k!="generic":
                ready=np.isin(r["opt"],[a for a,m in self.type_ladder.meta.items() if m["ready"]])
            else:ready=np.full(len(x),self.ladder.meta[1]["ready"])
            # Only proposed nonzero subtractions on eligible windows.
            use=ready&np.any(arms[k]!=x,axis=(1,2))
            z=x.copy()
            if use.any():z[use]=self.template.protect(x[use],arms[k][use],e[use])
            arms["protected_"+k]=z
        return arms
    def score(self,x,good=None):
        f=so.eeg_features(x,self.names,self.fs);q=np.isfinite(f).all(1)
        if good is not None:q&=good
        a=np.full((len(x),3),np.nan)
        if q.any():a[q]=self.head.predict_proba(self.scale.transform(f[q]))
        return a,f
    def process(self,r):
        scores={k:[] for k in ARMS};features={k:[] for k in ARMS};active={k:[] for k in ARMS}
        for i in range(0,len(r["x"]),32):
            a=sub(r,slice(i,i+32));arms=self.signals(a);raw,rf=self.score(a["x"]);good=np.isfinite(raw).all(1)
            cache=[]
            for k,x in arms.items():
                found=next(((v,f,bad) for prior,v,f,bad in cache if np.array_equal(x,prior,equal_nan=True)),None)
                if found is None:
                    v,f=raw.copy(),rf.copy()
                    changed=good&np.any(x!=a["x"],axis=(1,2))
                    if changed.any():
                        v[changed],f[changed]=self.score(x[changed])
                    bad=good&~np.isfinite(v).all(1);v[bad]=raw[bad];f[bad]=rf[bad]
                    cache.append((x,v,f,bad))
                else:v,f,bad=found
                scores[k].append(v);features[k].append(f);active[k].append(np.any(x!=a["x"],axis=(1,2))&good&~bad)
        s={k:np.concatenate(a) for k,a in scores.items()};f={k:np.concatenate(a) for k,a in features.items()};act={k:np.concatenate(a) for k,a in active.items()}
        valid=np.isfinite(s["raw"]).all(1);v={k:a for k,a in r.items() if k not in ("x","e","trace")}
        v.update(valid=valid,ocular_load=cf.load(r["e"],self.fs))
        for k in ROUTES:
            base=s["raw"];q=act[k]&(old.commands(base)==0)&(old.commands(s[k])>0)
            z=base.copy();z[q]=s[k][q];s[k+"_rescue"]=z
        return v,s,f,act
    @staticmethod
    def compare(v,a,b):
        m=old.compare(v,a,b);p,q=old.commands(a),old.commands(b)
        w=(v["y"]>0)&v["valid"]&(q>0)&(q!=v["y"])&(q!=p)
        m["new_wrong_windows"]=int(w.sum());m["pass_risk"] &= not w.any()
        m["pass_risk"]=bool(m["pass_risk"])
        return m
    def choose(self,t,c):
        def metrics(r):
            v,s,_,_=self.process(r)
            return {k:self.compare(v,s["raw"],s[k]) for k in (a+"_rescue" for a in ROUTES)}
        a=metrics(t);good=[k for k,m in a.items() if m["pass_risk"]]
        chosen=max(good,key=lambda k:sum(a[k]["metrics"]["correct"])) if good else "raw"
        b=metrics(c);route=chosen if chosen!="raw" and b[chosen]["pass_risk"] else "raw"
        return route,dict(chosen=chosen,authorized=route,tune=a,confirmation=b,template=self.template.meta,
            generic_ladder=self.ladder.meta,type_ladder=self.type_ladder.meta,prior=self.prev.model.metadata(),prior_generic=self.prev.generic.meta)
    def report(self,r,route):
        v,s,f,act=self.process(r);load=v["ocular_load"];y=v["y"];q=v["valid"]
        masks={"low":load<=self.template.cutoff,"high":load>self.template.cutoff}
        if self.optical:masks.update({f"optical_{k}":v["opt"]==k for k in (-1,0,1,2,3)},natural_overlap=v["opt"]>0)
        strata={}
        for k,mask in masks.items():
            z=q&mask;strata[k]=dict(hand=[int((z&(y==j)).sum()) for j in (1,2)],negative=int((z&(y==0)).sum()),
                correct={a:[int((z&(y==j)&(old.commands(p)==j)).sum()) for j in (1,2)] for a,p in s.items()},
                false={a:int((z&(y==0)&(old.commands(p)>0)).sum()) for a,p in s.items()},
                active={a:int((z&p).sum()) for a,p in act.items()})
        return dict(windows=len(q),valid=int(q.sum()),route=route,metrics={k:self.compare(v,s["raw"],a) for k,a in s.items()},strata=strata,
            active={k:int(p.sum()) for k,p in act.items()}),v,s,f
    def additive(self,r,held):
        q=oc.valid(r["x"],r["e"]);load=cf.load(r["e"],self.fs)
        p=np.flatnonzero(q&(r["y"]>0)&(load<=self.template.cutoff))[:120]
        k=np.flatnonzero((held["kind"]=="ocular")&oc.valid(held["x"],held["e"]))[:120]
        n=min(len(p),len(k));p=p[:n];k=k[:n]
        if not n:return dict(pairs=0)
        a=sub(r,p);o=sub(held,k);x=a["x"];d=.5*oc.predictor(o["x"],self.fs);mix=dict(a,x=x+d,e=a["e"]+.5*o["e"])
        ref,_=self.score(x);den=np.maximum(np.linalg.norm(d.reshape(n,-1),axis=1),1e-12)
        results={}
        for name,w in self.signals(mix).items():
            v,_=self.score(w);results[name]=dict(relative_error=float(np.median(np.linalg.norm((w-x).reshape(n,-1),axis=1)/den)),
               same_original=int((old.commands(v)==old.commands(ref)).sum()),active=int(np.any(w!=mix["x"],axis=(1,2)).sum()),
               correct=[int(((a["y"]==j)&(old.commands(v)==j)).sum()) for j in (1,2)])
        return dict(pairs=n,original_correct=[int(((a["y"]==j)&(old.commands(ref)==j)).sum()) for j in (1,2)],arms=results)
def persist(out,stem,run,held,route,meta,extra=None):
    res,v,s,f=run.report(held,route);res["source"]=meta
    if extra is not None:res["additive"]=run.additive(held,extra)
    lock(out/f"{stem}-held.json",res)
    np.savez_compressed(out/f"{stem}-checkpoint.npz",**v,**{f"score_{k}":a for k,a in s.items()},**{f"feature_{k}":a for k,a in f.items()})
    print("HELD",stem,res["valid"],route,res["active"],res["metrics"][route]["metrics"],flush=True)
def eye(out,people,prepare):
    for p in people:
        stem=f"eye-{p}"
        f,a,m1=data.eye_record(p,1,prepare);h,b,m2=data.eye_record(p,2,prepare)
        if m2["date"]<=m1["date"]:raise ValueError("History chronology")
        boundary=h["start"][h["trial"]>=20].min()
        t=sub(b,(b["trial"]<19)&(b["start"]+1<=boundary));c=sub(b,(b["trial"]>=19)&(b["start"]>=boundary))
        run=Run(data.eye.NAMES,250,True).fit(f,a,t,c)
        route,hist=run.choose(sub(h,h["trial"]<20),sub(h,h["trial"]>=20))
        lock(out/f"{stem}-freeze.json",dict(history=hist,source=[m1,m2]))
        print("FROZEN",stem,route,run.template.meta,flush=True)
        r,_,m3=data.eye_record(p,3,prepare)
        if m3["date"]<=m2["date"]:raise ValueError("Held chronology")
        persist(out,stem,run,r,route,m3)
def bnci(out,people,prepare):
    for p in people:
        stem=f"bnci-{p}"
        try:tr,names,fs,sha=sb.a2_record(p,1,prepare)
        except ValueError as exc:
            if "Expected 3 calibration" not in str(exc):raise
            lock(out/f"{stem}-source-rejected.json",dict(reason=str(exc)));continue
        tr=prev.bnci_rows(tr);f,t,c=prev.cal_parts(tr);m=prev.motor_parts(tr);m=sub(m,m["y"]>=0)
        run=Run(names,fs,False).fit(sub(m,m["run"]<=5),f,t,c)
        route,hist=run.choose(sub(m,m["run"]==6),sub(m,m["run"]>=7))
        lock(out/f"{stem}-freeze.json",dict(history=hist,source=sha))
        print("FROZEN",stem,route,run.template.meta,flush=True)
        del tr,f,t,c,m
        h,n,fs2,sha2=sb.a2_record(p,2,prepare)
        if n!=names or fs2!=fs:raise ValueError("Montage mismatch")
        h=prev.bnci_rows(h);r=prev.motor_parts(h);r=sub(r,r["y"]>=0)
        persist(out,stem,run,r,route,sha2,h)
def kobler(out,root):
    def arrange(rows):
        r=demo.combine(rows)
        return typed.features(r["e"],demo.FS),r["opt"],np.concatenate([np.full(len(v[2]["opt"]),v[0]) for v in rows])
    f,t,c=map(arrange,source.split(demo.record(root,"train")))
    gate=cf.CompetitiveConfidence().fit(f,t,c)
    lock(out/"kobler-freeze.json",dict(confidence=gate.conf.metadata,strict=gate.meta,
        partition=list(map(lambda a:len(np.unique(a[2])),(f,t,c)))))
    x,y,g=arrange(demo.record(root,"test"));legacy,_=gate.conf.choose(x)
    arms=dict(legacy=legacy,competitive=gate.choose(x,False),strict=gate.choose(x))
    res={name:{k:dict(positive=int((y==k).sum()),accepted=int(((y==k)&(p==k)).sum()),false=int(((y!=k)&(p==k)).sum()),
        wrong_groups=int((~cf.group_success(y!=k,g,p!=k)).sum())) for k in cf.TYPES} for name,p in arms.items()}
    lock(out/"kobler-held.json",res);print("KOBLER",res,flush=True)
    np.savez_compressed(out/"kobler-checkpoint.npz",features=x,labels=y,trial=g,**arms)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.2.0"));p.add_argument("--study",choices=("eye","bnci","kobler"),required=True);p.add_argument("--people",nargs="+",type=int);p.add_argument("--prepare",action="store_true");p.add_argument("--kobler-root",type=Path)
    a=p.parse_args();a.report.mkdir(parents=True,exist_ok=True);lock(a.report/"protocol.json",POLICY)
    if a.study=="kobler":kobler(a.report,a.kobler_root)
    else:globals()[a.study](a.report,a.people or POLICY["eye_fresh"]+POLICY["eye_reanalysis"] if a.study=="eye" else a.people or POLICY["bnci_reanalysis"],a.prepare)
