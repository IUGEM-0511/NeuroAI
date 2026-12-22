"""v3.6 domain-balanced training, separate validation and WBCIC challenge."""
import argparse,json,time
from pathlib import Path
import numpy as np
from . import openbmi_scale_data as ob
from . import openbmi_scale_benchmark as source
from . import openbmi_calibration_benchmark as met
from . import cho_temporal_data as cho
from . import device_quality as q
from . import decoupled_benchmark as v34
from . import weibo_split_data as weibo
from . import split_risk_benchmark as v35
from . import wbcic_domain_data as wbcic
from . import domain_open as model

REPORT=Path("reports/v3.6.0")
SPLITS={
 "OpenBMI":(tuple(range(1,25)),tuple(range(25,31)),tuple(range(31,37)),tuple(range(37,55))),
 "Cho2017":(tuple(range(1,31)),tuple(range(31,37)),tuple(range(37,43)),tuple(range(43,53))),
 "Weibo2014":(tuple(range(1,6)),(6,),(7,),(8,9,10))
}
METHODS=("baseline","legacy_split","pooled_raw","pooled_aligned","stable_aligned","target_guard","verified_guard","veto_baseline","fixed_recovery","frozen_recovery","selected_policy")
RANKINGS=("legacy","raw","aligned","stable")

def tag(z,domain):
    v=dict(z);v["domain"]=domain;return v

def data_sets(cache=ob.CACHE,ccache=cho.CACHE,rel=cho.RELATIVE_CACHE,qcache=q.CACHE,wcache=weibo.CACHE):
    digest=ob.digest_rows(ob.NEW_MANIFEST);crows=cho.manifest(ccache);rr=cho.manifest(rel);qr=cho.manifest(qcache);wr=weibo.manifest(wcache)
    if crows!=rr or crows!=qr:raise ValueError("Mismatched Cho source manifests")
    def get(name,p,phase):
        if name=="OpenBMI":return tag(ob.load_cache(cache,p,2 if phase==3 else 1,digest)[0],name)
        if name=="Cho2017":
            s=cho.load(ccache,p,crows);r=cho.load(rel,p,rr,relative=True);qq=q.load(qcache,p,qr)
            return tag(v34.match_quality(s,r,qq),name)
        if name=="Weibo2014":return tag(weibo.load(wcache,p,wr),name)
        raise ValueError("Unknown source domain")
    lists=[[],[],[],[]]
    for name,sets in SPLITS.items():
        for phase,ids in enumerate(sets):
            lists[phase].extend(get(name,p,phase) for p in ids)
    donors=[get("OpenBMI",p,0) for p in ob.DONOR]
    return lists,donors

class System:
    def __init__(self,train,cal,donors):
        self.legacy=v35.Pair(donors,source.Donors(donors))
        self.models={"raw":model.DomainModel(train,False,False),"aligned":model.DomainModel(train,True,False),"stable":model.DomainModel(train,True,True)}
        self.verifier=model.ErrorVerifier([self.evaluate(z,False) for z in cal])
    def evaluate(self,z,verify=True):
        # Evaluation labels are retained exclusively for later metrics.
        old=self.legacy.evaluate(z);leg=old["raw"]
        legacy=np.column_stack([leg,leg[:,0]*np.maximum(leg[:,1],1-leg[:,1])])
        r=dict(domain=z["domain"],person=z["p"],y=z["y"],ok=z["ok"]&bool(z["ref_ok"]),base=old["base"],legacy=legacy)
        for k,m in self.models.items():r[k]=m.score(z)
        if verify:r["verify"]=self.verifier.score(r)
        return r

def predict(r,lock):
    ok=r["ok"];s=r["stable"]
    return dict(baseline=r["base"].copy(),legacy_split=model.direct(r["legacy"],ok),
                pooled_raw=model.direct(r["raw"],ok),pooled_aligned=model.direct(r["aligned"],ok),
                stable_aligned=model.direct(s,ok),target_guard=model.direct(s,ok,target=.65),
                verified_guard=model.direct(s,ok,target=.65,verifier=r["verify"]),
                veto_baseline=model.veto(r),fixed_recovery=model.candidate(r,model.FIXED),frozen_recovery=model.candidate(r,lock["params"]),
                selected_policy=r["base"].copy())

def counts(records,ps):
    out={}
    for name,selector in (("rest",lambda y:y==0),("left",lambda y:y==1),("right",lambda y:y==2),("other",lambda y:y>2)):
        take=[selector(r["y"]) for r in records];v=np.concatenate([p[i] for p,i in zip(ps,take)])
        out[name]=dict(total=len(v),left=int((v==1).sum()),right=int((v==2).sum()),rejected=int((v==-1).sum()))
    return out

def summary(records,lock):
    ps=[predict(r,lock) for r in records];out={k:counts(records,[p[k] for p in ps]) for k in METHODS}
    paired={k:model.changes(records,[p[k] for p in ps]) for k in METHODS if k!="baseline"}
    auc={k:{"motion":[],"hand":[],"target_vs_other":[]} for k in RANKINGS}
    high=dict(proposed_correct=0,proposed_wrong=0,vetoed_correct=0,vetoed_wrong=0,wrong_rest=0,wrong_other=0,wrong_direction=0)
    for r in records:
        y=r["y"];ok=r["ok"];hand=ok&((y==1)|(y==2));movement=ok&(y>0)
        for k in RANKINGS:
            s=r[k]
            auc[k]["motion"].append(met.binary_auc(y[ok]>0,s[ok,0]))
            auc[k]["hand"].append(met.binary_auc(y[hand]==2,s[hand,1]))
            auc[k]["target_vs_other"].append(met.binary_auc(y[movement]<=2,s[movement,2]))
        s=r["stable"]
        p=model.direct(s,ok,.70,.70);v=model.direct(s,ok,.70,.70,.65,r["verify"],.70)
        hit=p>0;correct=hit&(p==y);wrong=hit&(p!=y)
        high["proposed_correct"]+=int(correct.sum());high["proposed_wrong"]+=int(wrong.sum())
        high["vetoed_correct"]+=int((correct&(v==-1)).sum());high["vetoed_wrong"]+=int((wrong&(v==-1)).sum())
        high["wrong_rest"]+=int((wrong&(y==0)).sum());high["wrong_other"]+=int((wrong&(y>2)).sum());high["wrong_direction"]+=int((wrong&hand).sum())
    return dict(people=len(records),segments=sum(len(r["y"]) for r in records),quality_rejected=sum(int((~r["ok"]).sum()) for r in records),
                methods=out,paired=paired,auc={k:{j:met.aggregate(a) for j,a in v.items()} for k,v in auc.items()},high_confidence=high)

def screen(records,lock,fresh=False):
    if lock["params"] is None:return dict(empirical=False,promoted=False,reason="no_development_candidate")
    d=model.changes(records,[model.candidate(r,lock["params"]) for r in records])
    return dict(empirical=bool(model.strict(d)),comparison=d,promoted=False,statistical=False,reason="small cue-defined offline cohort; no deployment approval")

def run(cache=ob.CACHE,ccache=cho.CACHE,rel=cho.RELATIVE_CACHE,qcache=q.CACHE,wcache=weibo.CACHE,external=wbcic.CACHE,report=REPORT,source_only=False):
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    (train,cal,dev,audit),donors=data_sets(cache,ccache,rel,qcache,wcache)
    sys=System(train,cal,donors)
    devr=[sys.evaluate(z) for z in dev]
    lock=dict(protocol="v3.6.0",selection=model.select(devr),splits={k:[list(s) for s in v] for k,v in SPLITS.items()},
              external="WBCIC-SHU nm001382 v1.0.0, all 11 three-class participants first session",
              domain_equal_mass=True,cho_training="relative-only research data; original physical gate unchanged",
              training_counts=sys.models["stable"].training_counts,verifier_hard_wrong=sys.verifier.hard_wrong,
              stable_features={k:len(v) for k,v in sys.models["stable"].masks.items()})
    lp=report/"frozen_policy.json"
    if lp.exists() and json.loads(lp.read_text())!=lock:raise ValueError("Lock changed")
    lp.write_text(json.dumps(lock,indent=2)+"\n");print("FROZEN",json.dumps(lock),flush=True)
    audit_r=[sys.evaluate(z) for z in audit]
    groups={"development":summary(devr,lock["selection"])}
    for name in SPLITS:
        groups[name+"_retrospective"]=summary([r for r in audit_r if r["domain"]==name],lock["selection"])
    # Cho relative is never a live physical policy. Preserve strict all-reject replay.
    cs=cho.manifest(ccache)
    strict=[sys.evaluate(tag(cho.load(ccache,p,cs),"Cho2017")) for p in SPLITS["Cho2017"][3]]
    groups["Cho2017_strict_retrospective"]=summary(strict,lock["selection"])
    result=dict(version="3.6.0",lock=lock,groups=groups,screen=screen(audit_r,lock["selection"]),release=False,
                data=dict(source_segments={k:sum(int(z["ok"].sum()) for z in train if z["domain"]==k and model.usable(z)) for k in SPLITS},
                          reused_source_domains=3,new_wbcic=0),source_seconds=round(time.monotonic()-start,2))
    (report/"source_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("SOURCE COMPLETE",result["data"],result["source_seconds"],flush=True)
    if source_only:return result
    return finish(result,sys,external,report,start)

def finish(result,sys,external,report,start):
    rows=wbcic.manifest(external);lock=result["lock"]["selection"]
    for relative in (False,True):
        records=[sys.evaluate(tag(wbcic.load(external,p,rows,relative),"WBCIC-SHU")) for p in wbcic.PEOPLE]
        tagname="relative" if relative else "physical"
        a=records[:len(wbcic.AUDIT)];t=records[len(wbcic.AUDIT):]
        for k,rr in (("audit",a),("final",t),("combined",records)):result["groups"]["WBCIC_"+tagname+"_"+k]=summary(rr,lock)
        if not relative:result["external_screen"]={"audit":screen(a,lock,True),"final":screen(t,lock,True)}
    result["data"].update(new_wbcic=len(wbcic.PEOPLE),new_files=len(rows),new_bytes=sum(v["size"] for v in rows.values()))
    result["seconds"]=round(time.monotonic()-start,2)
    (report/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("COMPLETE",result["data"],result["seconds"],flush=True)
    return result

def external_only(cache,ccache,rel,qcache,wcache,external,report):
    start=time.monotonic();result=json.loads((report/"source_metrics.json").read_text());lock=json.loads((report/"frozen_policy.json").read_text())
    if result["lock"]!=lock:raise ValueError("Frozen lock changed")
    (train,cal,dev,_),donors=data_sets(cache,ccache,rel,qcache,wcache)
    sys=System(train,cal,donors)
    if model.select([sys.evaluate(z) for z in dev])!=lock["selection"]:raise ValueError("Selection changed")
    return finish(result,sys,external,report,start)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,default in (("cache",ob.CACHE),("cho",cho.CACHE),("relative",cho.RELATIVE_CACHE),("quality",q.CACHE),("weibo",weibo.CACHE),("external",wbcic.CACHE),("report",REPORT)):p.add_argument("--"+key,type=Path,default=default)
    p.add_argument("--source-only",action="store_true");p.add_argument("--external-only",action="store_true");a=p.parse_args()
    if a.external_only:return external_only(a.cache,a.cho,a.relative,a.quality,a.weibo,a.external,a.report)
    run(a.cache,a.cho,a.relative,a.quality,a.weibo,a.external,a.report,a.source_only)
if __name__=="__main__":main()
