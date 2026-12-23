"""v3.8 independently held-out Wang2025 fine-rhythm replay."""
import argparse,json,itertools,time
from pathlib import Path
import numpy as np
from . import rhythm_data as rd
from . import rhythm_features as rf
from . import rhythm_personal as m
from . import physio_transfer as pt
from . import domain_open as prior
from . import openbmi_calibration_benchmark as met

REPORT=Path("reports/v3.8.0")
GRID=tuple(itertools.product((.6,.7,.8),(.6,.7),(.5,.65),(.5,.65),(.5,.65)))
FIXED=(.7,.7,.50,.65,.50)

def record(z,f,s,u,v=None):
    ix=f["later"];return dict(domain=z["domain"],person=z["p"],run=z["run"],y=z["y"][ix],ok=f["ok"][ix],s=s[ix],u=u[ix],
        v=v[ix] if v is not None else None,profile=f["profile"],early=f["n_early"],omitted=int((~ix).sum()))
def score(models,mode,f):
    if mode!="conflict_aware":return models[mode].score(f)
    return m.resolve(models["fixed_residual"].score(f),models["personal_residual"].score(f),f["profile"])
def predict(models,mode,data,verifier=None):
    out=[]
    for z,f in data:
        s,u=score(models,mode,f);v=verifier.score(s,u,f["ok"]) if verifier else None
        out.append(record(z,f,s,u,v))
    return out
def cmd(r,params=None):return pt.commands(r["s"],r["u"],r["ok"],params,r["v"])
def changes(records,base,params):
    out={f"{j}->{k}":dict(added=0,removed=0) for j in m.CLASSES for k in (1,2)}
    for r,b in zip(records,base):
        a=pt.recover(b,r["s"],r["u"],r["ok"],r["v"],params)
        for j in m.CLASSES:
            for k in (1,2):
                q=r["y"]==j;d=out[f"{j}->{k}"];d["added"]+=int((q&(a==k)&(b!=k)).sum());d["removed"]+=int((q&(b==k)&(a!=k)).sum())
    return out
def passes(d):
    g=[d["1->1"]["added"]-d["1->1"]["removed"],d["2->2"]["added"]-d["2->2"]["removed"]]
    return min(g)>=0 and sum(g)>0 and all(x["added"]==0 for k,x in d.items() if k not in ("1->1","2->2"))
def select(records,base):
    a=[]
    for par in GRID:
        d=changes(records,base,par)
        if passes(d):a.append((d["1->1"]["added"]+d["2->2"]["added"],par))
    return dict(params=list(max(a)[1]) if a else None,eligible=len(a))
def counts(records,ps):
    c={}
    for k,name in m.CLASSES.items():
        t=l=r=0
        for z,p in zip(records,ps):
            q=z["y"]==k;t+=int(q.sum());l+=int((q&(p==1)).sum());r+=int((q&(p==2)).sum())
        c[name]=dict(total=t,left=l,right=r,rejected=t-l-r)
    return c
def profile_stats(records):
    res=dict(records=len(records),available=0,mu={},beta={},mu_reliable=0,beta_reliable=0,early_valid=0,omitted=0)
    for z in records:
        res["early_valid"]+=z["early"];res["omitted"]+=z["omitted"];p=z["profile"]
        if p is None:continue
        res["available"]+=1
        for j,k in enumerate(("mu","beta")):
            v=str(p["peaks"][j]);res[k][v]=res[k].get(v,0)+1;res[k+"_reliable"]+=int(p["reliable"][j])
    return res
def summarize(records,base,lock):
    au={k:[] for k in ("motion","hand","target_other","target_foot","target_tongue","verifier")}
    hc=dict(correct=0,wrong=0,veto_correct=0,veto_wrong=0,wrong_by_class={name:0 for name in m.CLASSES.values()})
    for r in records:
        y=r["y"];ok=r["ok"];s=r["s"];u=r["u"];hand=ok&np.isin(y,(1,2));mov=ok&(y>0)
        au["motion"].append(met.binary_auc(y[ok]>0,s[ok,0]));au["hand"].append(met.binary_auc(y[hand]==2,s[hand,1]))
        au["target_other"].append(met.binary_auc(y[mov]<=2,s[mov,2]))
        for k,n in ((3,"target_foot"),(7,"target_tongue")):
            i=ok&np.isin(y,(1,2,k));au[n].append(met.binary_auc(y[i]<=2,s[i,2]))
        p=prior.direct(s,ok,.7,.7);hit=p>0;cor=hit&(p==y);err=hit&(p!=y);v=cmd(r,FIXED)
        hc["correct"]+=int(cor.sum());hc["wrong"]+=int(err.sum());hc["veto_correct"]+=int((cor&(v==-1)).sum());hc["veto_wrong"]+=int((err&(v==-1)).sum())
        for k,name in m.CLASSES.items():hc["wrong_by_class"][name]+=int((err&(y==k)).sum())
        au["verifier"].append(met.binary_auc(cor[hit],r["v"][hit,p[hit]-1]))
    d=changes(records,base,lock["params"])
    return dict(auc={k:met.aggregate(v) for k,v in au.items()},direct=counts(records,[cmd(r) for r in records]),
                guarded=counts(records,[cmd(r,FIXED) for r in records]),high_confidence=hc,
                recovery=dict(changes=d,passed=bool(lock["params"] is not None and passes(d)),promoted=False))
def run(cache=rd.CACHE,report=REPORT):
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True);rows=rd.manifest(cache);allr=list(rf.records(rows))
    source=[rf.load(cache,*v) for v in allr if v[0]!="Wang2025"]
    source=[(z,m.features(z,relative=z["domain"]=="Cho2017")) for z in source]
    train=[v for v in source if v[0]["p"]<=6];cal=[v for v in source if 7<=v[0]["p"]<=8];dev=[v for v in source if 9<=v[0]["p"]<=10]
    models={k:m.Decoder(train,k) for k in m.MODES if k!="conflict_aware"}
    ver={k:pt.Verifier(predict(models,k,cal)) for k in m.MODES}
    dr={k:predict(models,k,dev,ver[k]) for k in m.MODES};base=[cmd(r) for r in dr["fixed_power"]]
    locks={k:select(dr[k],base) for k in m.MODES}
    lock=dict(train_people=models["fixed_power"].train_counts,train_segments=models["fixed_power"].segments,
             budgets=dict(early_trials=m.BUDGET,min_segments=m.MIN,grid=len(GRID)),selection=locks,
             source="Cho2017 relative-only + Weibo2014 observed-scale; source IDs 1–6 train, 7–8 error calibration, 9–10 strategy development",
             independent="Wang2025 all IDs 1–15 day 1 calibration and day 2 feedback, no target labels fit")
    f=report/"frozen_policy.json"
    if f.exists() and json.loads(f.read_text())!=lock:raise ValueError("Source freeze changed")
    f.write_text(json.dumps(lock,indent=2)+"\n");print("LOCK",lock,flush=True)
    result=dict(version="3.8.0",lock=lock,groups={},release=False,source_stability=m.source_stability(train),new_source_bytes=sum(v["size"] for v in rows["Wang2025"]),source_bytes=sum(v["size"] for d in ("Cho2017","Weibo2014") for v in rows[d]))
    def group(name,data):
        rr={k:predict(models,k,data,ver[k]) for k in m.MODES}
        ref=rr["fixed_power"];base=[cmd(r) for r in ref]
        result["groups"][name]=dict(records=len(ref),segments=sum(len(r["y"]) for r in ref),quality_rejected=sum(int((~r["ok"]).sum()) for r in ref),profiles=profile_stats(ref),
               modes={k:summarize(v,base,locks[k]) for k,v in rr.items()})
        print("GROUP",name,result["groups"][name]["profiles"],{k:{j:v["auc"][j]["median"] for j in ("motion","hand","target_other","target_tongue")} for k,v in result["groups"][name]["modes"].items()},flush=True)
    for d in ("Cho2017","Weibo2014"):group(d+"_development",[v for v in dev if v[0]["domain"]==d])
    # Never load target labels into training or threshold calibration above.
    external=[rf.load(cache,*v) for v in allr if v[0]=="Wang2025"]
    external_features=[(z,m.features(z)) for z in external]
    for run in rd.WANG_RUNS:
        group("Wang2025_"+run,[v for v in external_features if v[0]["run"]==run])
    pp={(z["p"],z["run"]):f["profile"] for z,f in external_features}
    result["paired_profile_consistency"]=m.profile_consistency([(pp[(p,rd.WANG_RUNS[0])],pp[(p,rd.WANG_RUNS[1])]) for p in rd.WANG_PEOPLE])
    result["cho_strict_physical"]=dict(segments=sum(int(pt.split_trials(z["trial"],m.BUDGET)[1].sum()) for z,_ in source if z["domain"]=="Cho2017"),
         accepted=sum(int((z["physical"]&pt.split_trials(z["trial"],m.BUDGET)[1]).sum()) for z,_ in source if z["domain"]=="Cho2017"))
    result["seconds"]=round(time.monotonic()-start,2)
    (report/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=rd.CACHE);p.add_argument("--report",type=Path,default=REPORT);a=p.parse_args();run(a.cache,a.report)
if __name__=="__main__":main()
