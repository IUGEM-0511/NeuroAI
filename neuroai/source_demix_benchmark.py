"""Frozen historical fit/tune/confirmation and held ocular/motor comparisons.
Raw command policy remains unchanged. No human-subject outcomes are public."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import source_demix as dm, source_demix_data as data, ocular_correction as oc
from . import identifiable_ocular as io, typed_ocular_benchmark as old, spatial_ocular_benchmark as sb, spatial_ocular as so
from . import typed_ocular as typed, typed_spatial_demo as demo, identifiable_calibration_demo as source, physio_ocular as po
from .delayed_intent_benchmark import lock
POLICY=dict(version="6.1.0",fresh_eye=data.PEOPLE,bnci=(1,4,7),
    ocular="EEGEyeNet pinned dot-task, one person, physical orbital electrode differences plus independent optical event sample clock; chronological 40/20/20/20 percent duration fit/tune/confirm/held with 1s boundary guard; separate Kobler instructed type recording existing source, historical partitions by whole trial, independent test file",
    historical_eye="new complete eligible participant IDs 14–17 by source manifest, no performance selection; days 1/2 fit/tune/check, session 2 first/last 20 trials; day3 held; event-centered disjoint windows only from verified optical non-imagery intervals, no visual cue boundary within 150ms; raw/fixed/6.0-style and joint/physical-temporal matched comparisons",
    physical_bnci="existing BNCI 2a subjects 1,4,7 reanalysis (not new subjects), true mixed ocular block and eyes-open/closed calibration disjoint chronological 40/30/30%, three physical EOG, no optical type truth. MI first 3 runs fit, run4 tune, last two confirm, day2 held",
    safety="per-person no loss of either correct class, strict total gain, no new false commands or wrong-direction trials plus counts not worse, independently twice on history. Route frozen before held. Fixed thresholds as v6.0; raw baseline not displaced when insufficient. Post-cue raw negative unknown not scored; no runtime promotion.",
    separation="optical first-stage estimates EOG; historical per-electrode signed lag/gain, shifted-placebo and quiet control and independent confirmation. Known type required for multimodal application; no optical/EEG features in motor decoder. Eye-related neural activity can be correlated with the instrument; no causal exclusion proof. Completed-window lags offline, not conduction speed.",
    additive="secondary controlled overlap: held low-EOG MI proxy plus measured held ocular calibration low-band EEG/EOG, actual additive perturbation (not natural overlap or clean source truth); independent frozen models only, noise pair predetermined order; evaluate recovery of original waveform and original class decisions, never use for selecting route.")
ARMS=("raw","fixed","generic","temporal","joint")

def sub(r,q):return {k:v[q] for k,v in r.items()}
def merge(r):return sb.merge(r)
def data_cal(r):
    return {k:r[k] for k in ("x","e","opt","trace")}
def count(r):return {str(k):int((r["opt"]==k).sum()) for k in (-1,0,1,2,3)}
def bounded_stats(stats):
    return {k:float(np.max(stats[k],initial=0)) for k in io.KEYS}
def ocular_diagnostic(r,model,names,fs,known=True):
    x=r["x"];e=r["e"];j,js=model.apply(data_cal(r),"joint",known=True)
    p,ps=model.apply(data_cal(r),"physical",known=known)
    groups={}
    for k in range(4):
        q=(r["opt"]==k)&oc.valid(x,e)
        out={}
        for arm,v in (("raw",x),("physical",p),("joint",j)):
            if not q.any():out[arm]=None;continue
            d=x[q]-v[q];an=np.array([n.startswith("F") and not n.startswith("FC") for n in names]);an=an if an.any() else np.ones(len(names),bool)
            out[arm]=dict(coupling=float(np.median(so.coupling(v[q],e[q],fs,an))),energy=float(np.median(np.sum(d*d,(1,2))/np.maximum(so.centered_energy(x[q]),1e-12))))
        groups[str(k)]=dict(valid=int(q.sum()),joint_active=int((q&js["active"]).sum()),physical_active=int((q&ps["active"]).sum()),arms=out)
    return dict(windows=len(x),labels=count(r),valid=int(oc.valid(x,e).sum()),groups=groups,joint_max=bounded_stats(js),physical_max=bounded_stats(ps))

def optical(out,prepare=False):
    r,names,meta=data.physical_bids(prepare=prepare);duration=float(meta["duration"]);s=r["start"]
    bounds=(0,.4*duration,.6*duration,.8*duration,duration)
    f,t,c,h=[sub(r,(s>=a+1)&(s+1<=b-1)) for a,b in zip(bounds[:-1],bounds[1:])]
    lock(out/"optical-history.json",dict(source=meta,partition=[count(a) for a in (f,t,c)],held_boundary=bounds[3]))
    m=dm.PersonalDemix(names,250).fit(*map(data_cal,(f,t,c)))
    lock(out/"optical-freeze.json",m.metadata())
    res=ocular_diagnostic(h,m,names,250);lock(out/"optical-held.json",res);print("OPTICAL HELD",res,flush=True)
    np.savez_compressed(out/"optical-held-checkpoint.npz",features=so.eeg_features(h["x"],names,250),labels=h["opt"],start=h["start"],trace=h["trace"])

def kobler(root,out):
    train=demo.record(root,"train");r=list(map(demo.combine,source.split(train)))
    def add(r):return dict(r,trace=np.zeros((len(r["opt"]),demo.FS)))
    f,t,c=map(add,r);fs=demo.FS;names=demo.NAMES
    # Explicit physical-only type confidence, cue labels never passed to apply.
    conf=typed.TypeConfidence().fit(*[(typed.features(v["e"],fs),v["opt"]) for v in (f,t,c)])
    m=dm.PersonalDemix(names,fs,lap=demo.local()).fit(*map(data_cal,(f,t,c)))
    lock(out/"kobler-freeze.json",dict(model=m.metadata(),type_confidence=conf.metadata))
    held=add(demo.combine(demo.record(root,"test")));pred,_=conf.choose(typed.features(held["e"],fs));known=held["opt"].copy();r=dict(held,opt=np.where(pred>0,pred,-1))
    z,ss=m.apply(data_cal(r),"physical")
    res=dict(windows=len(pred),valid=int(oc.valid(r["x"],r["e"]).sum()),confidence=conf.audit(typed.features(r["e"],fs),known),maxima=bounded_stats(ss),groups={})
    for k in range(4):
        q=(known==k)&oc.valid(r["x"],r["e"]);a=np.array([x.startswith(("F","AF")) and not x.startswith("FC") for x in names])
        res["groups"][str(k)]=dict(valid=int(q.sum()),active=int((q&ss["active"]).sum()),raw_coupling=float(np.median(so.coupling(r["x"][q],r["e"][q],fs,a))) if q.any() else None,corrected_coupling=float(np.median(so.coupling(z[q],r["e"][q],fs,a))) if q.any() else None)
    lock(out/"kobler-held.json",res);print("KOBLER HELD",res,flush=True)

class MotorRun:
    def __init__(self,names,fs):
        self.names=names;self.fs=fs;self.model=dm.PersonalDemix(names,fs);self.base=None;self.generic=None;self.physical_unlabeled=False;self.heads={}
    def fit(self,f,t,c,kinds=(1,2,3),physical_unlabeled=False):
        self.physical_unlabeled=physical_unlabeled
        r=[data_cal(v) for v in (f,t,c)]
        self.model.fit(*r,kinds=kinds)
        if physical_unlabeled:self.model.joint={}
        def parts(r):
            q=r["opt"]>0;z=r["opt"]==0;return (r["x"][q],r["e"][q]),(r["x"][z],r["e"][z])
        self.generic=io.IdentifiableOcular(self.names,self.fs).fit(*(a for v in r for a in parts(v)))
        self.base=po.AdaptiveOcular.fit_regression(*parts(r[0])[0],self.fs,True)
        return self
    def transform(self,r):
        fs=self.fs;names=self.names;out={k:[] for k in ARMS};valid=[];activity={k:[] for k in ("temporal","joint")};maxima={k:[] for k in io.KEYS}
        for i in range(0,len(r["x"]),32):
            v=sub(r,slice(i,i+32));x,e=v["x"],v["e"];commonq=np.isfinite(so.eeg_features(x,names,fs)).all(1)
            fixed=so.fixed(self.base,x,e);generic=self.generic.apply(x,e)[0]["identifiable"]
            p,ps=self.model.apply(data_cal(v),"physical",known=not self.physical_unlabeled)
            j,js=self.model.apply(data_cal(v),"joint")
            # Corrected invalid EEG cannot change the test denominator.
            raw=so.eeg_features(x,names,fs)
            for k,w in zip(ARMS,(x,fixed,generic,p,j),strict=True):
                f=so.eeg_features(w,names,fs);bad=commonq&~np.isfinite(f).all(1);f[bad]=raw[bad];f[~commonq]=np.nan;out[k].append(f)
            valid.append(commonq);activity["temporal"].append(ps["active"]);activity["joint"].append(js["active"])
            for k in maxima:maxima[k].append(np.maximum(ps[k],js[k]))
        a={k:np.concatenate(v) for k,v in out.items()}
        return dict({k:v for k,v in r.items() if k not in ("x","e","trace")},**a,valid=np.concatenate(valid),active={k:np.concatenate(v) for k,v in activity.items()},maxima={k:np.concatenate(v) for k,v in maxima.items()})
    def train_heads(self,r):
        v=self.transform(r);q=v["valid"]&(v["y"]>=0);y=v["y"][q]
        if set(y)!={0,1,2}:raise ValueError("Missing classes")
        for k in ARMS:
            z=v[k][q];s=StandardScaler().fit(z);m=LogisticRegression(C=.1,class_weight="balanced",max_iter=500,random_state=0).fit(s.transform(z),y);self.heads[k]=(s,m)
    def scores(self,v):
        out={};q=v["valid"]
        for k,(s,m) in self.heads.items():
            a=np.full((len(q),3),np.nan);a[q]=m.predict_proba(s.transform(v[k][q]));out[k]=a
        # Additional conservative probability routing: only newly recovered
        # raw abstentions on an actively corrected window, never flips.
        for k in ("temporal","joint"):
            raw=out["raw"];cand=out[k];a=raw.copy();use=v["active"][k]&(old.commands(raw)==0)&(old.commands(cand)>0);a[use]=cand[use];out[k+"_recovery"]=a
        return out
    def fit_route(self,t,c):
        tv=self.transform(t);cv=self.transform(c);ts=self.scores(tv);cs=self.scores(cv)
        candidates=[k for k in ts if k!="raw"]
        k,rs=old.selection(tv,ts,candidates);allowed,rc=old.selection(cv,cs,[k])
        return allowed,dict(selected=k,authorized=allowed,tune=rs,confirmation=rc,calibration=self.model.metadata(),generic=self.generic.meta,fixed_ready=self.base.coef is not None)
    def report(self,r,route):
        v=self.transform(r);s=self.scores(v);base=s["raw"];result={k:old.compare(v,base,z) for k,z in s.items()}
        strata={}
        for k in sorted(set(v["opt"])):
            q=(v["opt"]==k)&v["valid"]&(v["y"]>0)
            strata[str(k)]=dict(hand=[int((q&(v["y"]==j)).sum()) for j in (1,2)],correct={a:[int((q&(v["y"]==j)&(old.commands(z)==j)).sum()) for j in (1,2)] for a,z in s.items()})
        return dict(windows=len(r["x"]),valid=int(v["valid"].sum()),route=route,metrics=result,active={k:int(z.sum()) for k,z in v["active"].items()},maxima=bounded_stats(v["maxima"]),strata=strata),v,s

def eye(out,prepare=False):
    for p in data.PEOPLE:
        f,a,meta1=data.eye_record(p,1,prepare);h,b,meta2=data.eye_record(p,2,prepare)
        if meta2["date"]<=meta1["date"]:raise ValueError("History chronology")
        t,c=sub(b,b["trial"]<19),sub(b,b["trial"]>=19)
        # Negative calibration windows precede/follow imagery; discard the
        # boundary between trial halves so adjacent intervals cannot leak.
        t=sub(t,t["start"]+1<=h["start"][h["trial"]>=20].min())
        c=sub(c,c["start"]>=h["start"][h["trial"]>=20].min())
        model=MotorRun(data.eye.NAMES,250).fit(a,t,c)
        model.train_heads(f);route,history=model.fit_route(sub(h,h["trial"]<20),sub(h,h["trial"]>=20))
        lock(out/f"eye-{p}-freeze.json",dict(history=history,source=[meta1,meta2],counts=[count(a),count(t),count(c)]))
        print("EYE HISTORY",p,count(a),count(t),count(c),route,flush=True)
        r,_,meta3=data.eye_record(p,3,prepare)
        if meta3["date"]<=meta2["date"]:raise ValueError("Held chronology")
        res,v,s=model.report(r,route);res["source"]=meta3;lock(out/f"eye-{p}-held.json",res)
        print("EYE HELD",p,res["valid"],res["active"],res["metrics"][route]["metrics"],flush=True)
        np.savez_compressed(out/f"eye-{p}-held-checkpoint.npz",**{k:a for k,a in v.items() if not isinstance(a,dict)},**{f"score_{k}":a for k,a in s.items()})

def bnci_rows(r):
    return dict(r,opt=np.where(r["kind"]=="ocular",1,np.where(np.isin(r["kind"],("eo","ec")),0,-1)),trace=np.zeros((len(r["x"]),250)),y=np.where(r["y"]>2,0,r["y"]))
def cal_parts(r):
    sections=[[] for _ in range(3)]
    for k in ("eo","ec","ocular"):
        a=np.flatnonzero(r["kind"]==k)
        for j,(s,e) in enumerate(zip((0,.4,.7),(.4,.7,1.))):
            sections[j].append(a[int(s*len(a)):int(e*len(a))])
    return [sub(r,np.sort(np.concatenate(a))) for a in sections]
def motor_parts(r):
    return sub(r,r["run"]>=3)

def additive(r,held,model):
    """Recorded additive perturbation, not naturally simultaneous data.
    Test the frozen model on deterministic pairs; underlying unmodified low-
    EOG MI is the recovery target, not perfectly clean neural ground truth."""
    q=oc.valid(r["x"],r["e"]);z=oc.predictor(r["e"],250);load=np.sqrt(np.mean(z*z,(1,2)))
    p=np.flatnonzero(q&(r["y"]>0)&(load<=np.median(load[q])))[:120]
    k=np.flatnonzero((held["kind"]=="ocular")&oc.valid(held["x"],held["e"]))[:120]
    n=min(len(p),len(k));p=p[:n];k=k[:n]
    if not n:return dict(pairs=0)
    a=sub(r,p);o=sub(held,k)
    # Actual measured ocular-associated EEG low-band waveform. Scale fixed
    # factor before held evaluation; no learned template used to generate it.
    x=a["x"];d=.5*oc.predictor(o["x"],250);e=.5*o["e"];mix=dict(a,x=x+d,e=a["e"]+e)
    base=so.eeg_features(x,model.names,250)
    original=model.heads["raw"][1].predict_proba(model.heads["raw"][0].transform(base))
    def evaluate(v):
        f=so.eeg_features(v,model.names,250);good=np.isfinite(f).all(1)&np.isfinite(base).all(1)
        pred=np.full((n,3),np.nan);s,m=model.heads["raw"];pred[good]=m.predict_proba(s.transform(f[good]))
        return dict(valid=int(good.sum()),relative_waveform_error=float(np.median(np.linalg.norm((v-x).reshape(n,-1),axis=1)/np.maximum(np.linalg.norm(d.reshape(n,-1),axis=1),1e-12))),same_original_decision=int((old.commands(pred)==old.commands(original)).sum()),correct=[int(((a["y"]==j)&(old.commands(pred)==j)).sum()) for j in (1,2)])
    p,ss=model.model.apply(data_cal(mix),"physical",known=False)
    g=model.generic.apply(mix["x"],mix["e"])[0]["identifiable"]
    return dict(pairs=n,raw_mixed=evaluate(mix["x"]),generic=evaluate(g),temporal=evaluate(p),original=evaluate(x),active=int(ss["active"].sum()))
def bnci(out,prepare=False):
    for p in POLICY["bnci"]:
        if (out/f"bnci-{p}-held.json").exists():continue
        try:tr,names,fs,sha=sb.a2_record(p,1,prepare)
        except ValueError as exc:
            # A participant with no full ocular calibration cannot be treated
            # as an independently calibrated participant; no outcome-based replacement.
            lock(out/f"bnci-{p}-source-rejected.json",dict(reason=str(exc)));print("BNCI SOURCE REJECTED",p,str(exc),flush=True);continue
        tr=bnci_rows(tr);f,t,c=cal_parts(tr)
        model=MotorRun(names,fs).fit(f,t,c,kinds=(1,),physical_unlabeled=True)
        m=motor_parts(tr);m=sub(m,m["y"]>=0);model.train_heads(sub(m,m["run"]<=5))
        route,history=model.fit_route(sub(m,m["run"]==6),sub(m,m["run"]>=7))
        lock(out/f"bnci-{p}-freeze.json",dict(history=history,source=sha))
        del tr,m,f,t,c
        held,hn,hfs,sha2=sb.a2_record(p,2,prepare);held=bnci_rows(held);r=motor_parts(held);r=sub(r,r["y"]>=0)
        if hn!=names or hfs!=fs:raise ValueError("Montage mismatch")
        res,v,s=model.report(r,route);res["source"]=sha2;res["additive"]=additive(r,held,model)
        lock(out/f"bnci-{p}-held.json",res);print("BNCI HELD",p,res["active"],route,res["metrics"][route]["metrics"],res["additive"],flush=True)
        np.savez_compressed(out/f"bnci-{p}-held-checkpoint.npz",**{k:a for k,a in v.items() if not isinstance(a,dict)},**{f"score_{k}":a for k,a in s.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.1.0"));p.add_argument("--prepare",action="store_true");p.add_argument("--study",choices=("eye","bnci","optical","kobler"),required=True);p.add_argument("--kobler-root",type=Path);a=p.parse_args();a.report.mkdir(parents=True,exist_ok=True);lock(a.report/"protocol.json",POLICY)
    if a.study=="kobler":kobler(a.kobler_root,a.report)
    else:globals()[a.study](a.report,a.prepare)
