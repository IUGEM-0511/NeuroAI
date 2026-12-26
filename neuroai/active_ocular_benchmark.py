"""v6.3 grouped acquisition and paired conditional routing, research only."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from . import active_ocular as ac, counterfactual as cf, counterfactual_benchmark as prior
from . import source_demix_benchmark as prev, source_demix as demix, source_demix_data as data
from . import ocular_correction as oc, identifiable_ocular as io, spatial_ocular as so, spatial_ocular_benchmark as sb
from . import typed_ocular_benchmark as old
from .delayed_intent_benchmark import lock
POLICY=dict(version="6.3.0",eye_native_new=[2,3,4,5],eye_replay=[14,15,16,17,18,23],bnci_replay=[1,2,3,5,6,7,8,9],
    partition="Eye date1 fit; date2 first ten trials ocular tune, second ten ocular check; same date2 first twenty imagery only for consensus witness, trials20-29 motor-route tune, 30-39 independent motor-route check. Date3 held. Guard between intervals. No negative-task windows in template stability partition except fixation/rest reference; ocular tune/check and template negatives may overlap but not routing. BNCI first three MI runs fit raw, runs3/4 protection primary, run5 stability; run6 routing tune, runs7/8 check; day2 held. Calibration groups disjoint chronological 40/30/30% with boundary groups removed.",
    active="Retrospective historical pool with known ocular labels; grouped D-optimal-like leverage of robust capped physical EOG features. 4/8/16/32 prespecified budgets; one valid window per group; actual matched generic and temporal experts trained on selected fit groups. Select by tune, independent check. Both methods use same actual positive group budget and identical quiet controls; no held data in selector.",
    pairs="Within person/date, same action and one-second cue-relative phase, same BNCI run, different trial; nearest within 20 trials. No trial reused; optical event vs optically clean/low EOG, or high vs low physical EOG proxy. Not same latent neural signal. Training route conditions use EOG load only, no held task labels.",
    protection="Consensus of separately estimated Mu/Beta class-vs-negative covariance axes when sign-invariant agreement >=.60. Eye date1/2 genuine historical cross-date; BNCI earlier run split only. No target-date template learning. Existing subtraction bound verification retained.",
    risk="Pair-validated condition-specific selector, only rescue prior window abstentions, no new wrong windows/trials, no new false commands, each hand nondecrease and strict total gain on both independent route tune/check; raw fallback. Fixed v6.2 thresholds and decoder method, no runtime change.",
    vertical="Known optical vertical events only, independent map similarity and cross-type evidence, >=8 groups per split and >=2 physical leads required. Native Eye single HEO cannot establish vertical source. Eye-only proxy calibration, not randomized simultaneous intervention.",release=False)
MODES=("chronological","active")
ARMS=tuple(f"{m}_{k}" for m in MODES for k in ("generic","temporal","joint"))
sub=ac.take

def split_cal(r,optical=False):
    a=[prior.cal_group(v,optical) for v in prev.cal_parts(r)] if not optical else r
    if not optical:
        ids=[set(v["group"]) for v in a]
        shared=(ids[0]&ids[1])|(ids[0]&ids[2])|(ids[1]&ids[2])
        a=[sub(v,~np.isin(v["group"],list(shared))) for v in a]
    return a

def raw_predict(head,scale,feat):
    q=np.isfinite(feat).all(1);s=np.full((len(feat),3),np.nan)
    if q.any():s[q]=head.predict_proba(scale.transform(feat[q]))
    return s
class Study:
    def __init__(self,names,fs,optical):
        self.names=tuple(names);self.fs=fs;self.optical=optical
        self.acq=ac.Acquisition(fs);self.template=ac.StableProtection(names,fs);self.vertical=ac.VerticalMap(fs)
        self.generic={};self.temporal={};self.joint={}
    def fit(self,m,reference,confirm_ref,f,t,c):
        self.template.fit_dates(reference,confirm_ref,self.optical)
        self.load_cut=float(np.quantile(cf.load(m["e"],self.fs)[oc.valid(m["x"],m["e"])],.85))
        self.acq.fit(f,t,c,kinds=(4,1,2,3) if self.optical else (4,))
        if self.optical:self.vertical.fit(f,t,c)
        def parts(r):
            p=np.flatnonzero((r["opt"]>0)&oc.valid(r["x"],r["e"]));q=np.flatnonzero((r["opt"]==0)&oc.valid(r["x"],r["e"]))
            return (r["x"][p],r["e"][p]),(r["x"][q],r["e"][q])
        quiet=ac.reliable_groups(f,0)
        for mode in MODES:
            selected=self.acq.selected.get((4,mode))
            if selected is None:continue
            a=sub(f,np.r_[selected,quiet])
            g=io.IdentifiableOcular(self.names,self.fs).fit(*(v for r in (a,t,c) for v in parts(r)))
            self.generic[mode]=g
            for k in ((1,2,3) if self.optical else (4,)):
                selection=self.acq.selected.get((k,mode))
                if selection is None:continue
                a=sub(f,np.r_[selection,quiet])
                kind=k if self.optical else 1
                self.temporal[mode,k]=demix.TemporalTemplate(self.names,self.fs,kind,"physical").fit(*map(prev.data_cal,(a,t,c)))
                if self.optical:self.joint[mode,k]=demix.TemporalTemplate(self.names,self.fs,k,"joint").fit(*map(prev.data_cal,(a,t,c)))
        feat=so.eeg_features(m["x"],self.names,self.fs);q=np.isfinite(feat).all(1)&(m["y"]>=0)
        self.scale=StandardScaler().fit(feat[q]);self.head=LogisticRegression(C=.1,class_weight="balanced",max_iter=500,random_state=0).fit(self.scale.transform(feat[q]),m["y"][q])
        return self
    def ready(self,k,m):
        return self.acq.meta.get(k,{}).get("matched",{}).get(m,{}).get("ready",False)
    def signals(self,r):
        x,e=r["x"],r["e"];out={"raw":x}
        for mode in MODES:
            for k in ("generic","temporal","joint"):out[f"{mode}_{k}"]=x.copy()
            if self.ready(4,mode) and mode in self.generic:
                candidate=self.generic[mode].apply(x,e)[0]["identifiable"]
                # Optical known-clean/unknown windows cannot be claimed as
                # type-known correction; permit generic physical-only expert
                # on supported EOG in any valid window, as prior comparator.
                if self.optical:candidate[r["opt"]==3]=x[r["opt"]==3] # independent vertical gate below
                q=np.any(candidate!=x,axis=(1,2))
                if q.any():out[f"{mode}_generic"][q]=self.template.protect(x[q],candidate[q],e[q])
            for k in ((1,2,3) if self.optical else (4,)):
                if not self.ready(k,mode) or (self.optical and k==3 and not self.vertical.meta.get("ready")):continue
                q=(r["opt"]==k) if self.optical else np.ones(len(x),bool)
                if not q.any():continue
                for name,models in (("temporal",self.temporal),("joint",self.joint)):
                    if (mode,k) not in models:continue
                    z,_=models[mode,k].apply(prev.data_cal(sub(r,q)))
                    out[f"{mode}_{name}"][q]=self.template.protect(x[q],z,e[q])
        return out
    def process(self,r):
        scores={k:[] for k in ("raw",*ARMS)};features={k:[] for k in scores};active={k:[] for k in scores}
        for i in range(0,len(r["x"]),32):
            a=sub(r,slice(i,i+32));arms=self.signals(a);rf=so.eeg_features(a["x"],self.names,self.fs);raw=raw_predict(self.head,self.scale,rf);good=np.isfinite(raw).all(1)
            cache=[]
            for k,x in arms.items():
                q=good&np.any(x!=a["x"],axis=(1,2));f=rf.copy();s=raw.copy()
                if q.any():
                    f[q]=so.eeg_features(x[q],self.names,self.fs);s[q]=raw_predict(self.head,self.scale,f[q])
                    bad=q&~np.isfinite(s).all(1);f[bad]=rf[bad];s[bad]=raw[bad];q&=~bad
                features[k].append(f);scores[k].append(s);active[k].append(q)
        f={k:np.concatenate(a) for k,a in features.items()};s={k:np.concatenate(a) for k,a in scores.items()};act={k:np.concatenate(a) for k,a in active.items()}
        v={k:a for k,a in r.items() if k not in ("x","e","trace")};v.update(valid=np.isfinite(s["raw"]).all(1),ocular_load=cf.load(r["e"],self.fs))
        return v,s,f,act
    def conditions(self,v):
        l=v["ocular_load"];return np.where(l>self.load_cut,2,np.where(l>self.template.cutoff,1,0))
    def route(self,v,s,act,mapping):
        z=s["raw"].copy();b=old.commands(z);condition=self.conditions(v)
        for i,k in mapping.items():
            if k=="raw":continue
            use=(condition==int(i))&act[k]&(b==0)&(old.commands(s[k])>0)
            z[use]=s[k][use]
        return z
    @staticmethod
    def pair_pass(m,k):
        return bool(m.get("pairs",0)>=4 and m["median"]>1e-8 and m["arms"][k]["median"]<=.98*m["median"] and m["arms"][k]["improved"]>=.5*m["pairs"])
    def pair_audit(self,r,v,f):
        p=ac.task_pairs(r,self.template.cutoff,self.fs,self.optical);conditions=self.conditions(v)
        return p,{str(i):ac.pair_metrics(f,p[conditions[p[:,0]]==i]) for i in (1,2)}
    def freeze(self,t,c):
        tv,ts,tf,ta=self.process(t);_,p=self.pair_audit(t,tv,tf)
        mapping={}
        for i in (1,2):
            m=p[str(i)];eligible=[k for k in ARMS if self.pair_pass(m,k)]
            mapping[str(i)]=min(eligible,key=lambda k:m["arms"][k]["median"]) if eligible else "raw"
        tune=self.route(tv,ts,ta,mapping);tm=prior.Run.compare(tv,ts["raw"],tune)
        cv,cs,cz,ca=self.process(c);_,pc=self.pair_audit(c,cv,cz)
        confirmation=self.route(cv,cs,ca,mapping);cm=prior.Run.compare(cv,cs["raw"],confirmation)
        pair_ok=all(k=="raw" or self.pair_pass(pc[i],k) for i,k in mapping.items())
        chosen=dict(mapping) if tm["pass_risk"] and cm["pass_risk"] and pair_ok else {"1":"raw","2":"raw"}
        return chosen,dict(proposed=mapping,authorized=chosen,tune_pairs=p,confirm_pairs=pc,tune_risk=tm,confirmation_risk=cm,
            acquisition=self.acq.meta,protection=self.template.meta,vertical=self.vertical.meta,load_cut=self.load_cut,
            experts={str(k):v.meta for k,v in {**{(m,"generic"):v for m,v in self.generic.items()},**{(m,k,"temporal"):v for (m,k),v in self.temporal.items()},**{(m,k,"joint"):v for (m,k),v in self.joint.items()}}.items()})
    def report(self,r,held_cal,mapping):
        v,s,f,act=self.process(r);pairs,pm=self.pair_audit(r,v,f);s["selected"]=self.route(v,s,act,mapping)
        # Diagnostic fixed-arm rescue compared separately, same raw risk.
        for k in ARMS:s[k+"_rescue"]=self.route(v,s,act,{"1":k,"2":k})
        res=dict(valid=int(v["valid"].sum()),windows=len(v["y"]),route=mapping,
            metrics={k:prior.Run.compare(v,s["raw"],a) for k,a in s.items()},active={k:int(a.sum()) for k,a in act.items()},
            pairs=ac.pair_metrics(f,pairs),pair_classes={str(k):int((v["y"][pairs[:,0]]==k).sum()) for k in (1,2)},conditions=pm,
            drift=self.template.drift(r,self.optical),calibration_audit=self.acq.audit(held_cal),vertical_audit=self.vertical.audit(held_cal) if self.optical else None)
        if self.optical:
            q=v["valid"]&(v["opt"]>0)&(v["y"]>0)
            res["natural_overlap"]=dict(windows=[int((q&(v["y"]==k)).sum()) for k in (1,2)],correct={a:[int((q&(v["y"]==k)&(old.commands(z)==k)).sum()) for k in (1,2)] for a,z in s.items()})
        return res,v,s,f,pairs
def persist(out,stem,st,r,cal,route,src):
    z,v,s,f,p=st.report(r,cal,route);z["source"]=src;lock(out/f"{stem}-held.json",z)
    # Save raw features plus changed row indices/values: exact reconstruction,
    # avoid duplicating raw for every inactive arm. No raw waveform.
    a=dict(v,matched_pairs=p,feature_raw=f["raw"],**{f"score_{k}":p for k,p in s.items()})
    for k in ARMS:
        same=(f[k]==f["raw"])|(np.isnan(f[k])&np.isnan(f["raw"]))
        changed=np.flatnonzero(~same.all(1))
        a[f"rows_{k}"]=changed;a[f"feature_{k}"]=f[k][changed]
    np.savez_compressed(out/f"{stem}-checkpoint.npz",**a)
    print("HELD",stem,z["valid"],"pairs",z["pairs"]["pairs"],"active",z["active"],"route",route,flush=True)
def eye(out,people,prepare):
    for p in people:
        stem=f"eye-{p}"
        if (out/f"{stem}-held.json").exists():continue
        # Check only source schema (not outcome) before accepting a cohort.
        import csv
        manifest=data.eye.manifest(prepare);missing=[]
        for day in (1,2,3):
            prefix=f"sourcedata/S{p:02d}/Sess{day:02d}/"
            paths=[k for k in manifest if k.startswith(prefix) and k.endswith("_sync.csv")]
            if len(paths)!=1:missing.append(dict(day=day,reason="unique sync sidecar missing"));continue
            path=data.eye.fetch(manifest,paths[0],prepare)
            with path.open() as stream:columns=set(next(csv.reader(stream)))
            if not {"Time","RecordingTimestamp","LocalTimeStamp","Blinks"}.issubset(columns):
                missing.append(dict(day=day,reason="device/EEG time-anchor fields absent",source=manifest[paths[0]]["checksum"]))
        if missing:
            lock(out/f"{stem}-source-rejected.json",dict(reason="optical synchronization source incomplete",days=missing))
            print("SOURCE REJECTED",stem,missing,flush=True);continue
        m,a,m1=data.eye_record(p,1,prepare);h,b,m2=data.eye_record(p,2,prepare)
        if m2["date"]<=m1["date"]:raise ValueError("history chronology")
        # First 20 trials for separate ocular calibration and historical
        # template confirmation; route never sees those trials.
        def bound(k):return h["start"][h["trial"]>=k].min()
        b10,b20=bound(10),bound(20)
        t=sub(b,(b["trial"]<9)&(b["start"]+1<=b10))
        c=sub(b,(b["trial"]>=9)&(b["trial"]<19)&(b["start"]>=b10)&(b["start"]+1<=b20))
        f,t,c=[prior.cal_group(v,True) for v in (a,t,c)]
        st=Study(data.eye.NAMES,250,True).fit(m,m,sub(h,h["trial"]<20),f,t,c)
        route,history=st.freeze(sub(h,(h["trial"]>=20)&(h["trial"]<30)),sub(h,h["trial"]>=30))
        lock(out/f"{stem}-freeze.json",dict(history=history,source=[m1,m2]))
        r,cal,m3=data.eye_record(p,3,prepare)
        if m3["date"]<=m2["date"]:raise ValueError("held chronology")
        persist(out,stem,st,r,prior.cal_group(cal,True),route,m3)
def bnci(out,people,prepare):
    for p in people:
        stem=f"bnci-{p}"
        if (out/f"{stem}-held.json").exists():continue
        try:r,names,fs,sha=sb.a2_record(p,1,prepare)
        except ValueError as e:
            if "Expected 3 calibration" not in str(e):raise
            lock(out/f"{stem}-source-rejected.json",dict(reason=str(e)));continue
        r=prev.bnci_rows(r);f,t,c=split_cal(r);m=prev.motor_parts(r);m=sub(m,m["y"]>=0)
        st=Study(names,fs,False).fit(sub(m,m["run"]<=5),sub(m,m["run"]<=4),sub(m,m["run"]==5),f,t,c)
        route,history=st.freeze(sub(m,m["run"]==6),sub(m,m["run"]>=7));lock(out/f"{stem}-freeze.json",dict(history=history,source=sha))
        del r,m,f,t,c
        h,n,fs2,sha2=sb.a2_record(p,2,prepare)
        if n!=names or fs2!=fs:raise ValueError("montage")
        h=prev.bnci_rows(h);r=prev.motor_parts(h);r=sub(r,r["y"]>=0)
        persist(out,stem,st,r,prior.cal_group(sub(h,h["run"]<3),False),route,sha2)
def kobler(out,root):
    from . import typed_spatial_demo as demo, identifiable_calibration_demo as source
    def arrange(rows):
        r=demo.combine(rows)
        return dict(r,group=np.concatenate([np.full(len(v[2]["opt"]),v[0]) for v in rows]))
    f,t,c=map(arrange,source.split(demo.record(root,"train")))
    model=ac.VerticalMap(demo.FS).fit(f,t,c)
    pooled=ac.transfer_fit(f,ac.reliable_groups(f,4),demo.FS)
    lock(out/"kobler-vertical-freeze.json",dict(source=source.POLICY,vertical=model.meta,partition=[len(np.unique(r["group"])) for r in (f,t,c)]))
    h=arrange(demo.record(root,"test"));result=dict(held_windows=len(h["opt"]),vertical=model.audit(h),pooled={str(k):ac.transfer_evidence(h,k,pooled,demo.FS) for k in (1,2,3)},support={str(k):len(ac.reliable_groups(h,k)) for k in range(4)})
    lock(out/"kobler-vertical-held.json",result)
    print("KOBLER",result,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.3.0"));p.add_argument("--study",choices=("eye","bnci","kobler"),required=True);p.add_argument("--people",nargs="+",type=int);p.add_argument("--prepare",action="store_true");p.add_argument("--kobler-root",type=Path)
    a=p.parse_args();a.report.mkdir(parents=True,exist_ok=True);lock(a.report/"protocol.json",POLICY)
    if a.study=="kobler":kobler(a.report,a.kobler_root)
    else:globals()[a.study](a.report,a.people or (POLICY["eye_native_new"]+POLICY["eye_replay"] if a.study=="eye" else POLICY["bnci_replay"]),a.prepare)
