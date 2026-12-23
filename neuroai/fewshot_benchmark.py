"""Cross-date few-shot shared-vs-personal decoder audit (research only)."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from . import fewshot_personal as m
from . import fewshot_wang_data as wang
from . import domain_open_benchmark as v36
from . import domain_open as prior
from . import openbmi_scale_data as ob
from . import wbcic_domain_data as wbcic
from . import openbmi_calibration_benchmark as met

REPORT=Path("reports/v3.9.0")
CAL=tuple(range(5,11));DEV=tuple(range(11,17));AUDIT=tuple(range(17,55))
GRID=tuple(itertools.product((.6,.7,.8),(.6,.7,.8),(.5,.65),(.5,.65,.8)))
FIXED=(.7,.65,.5,.65)
KEYS=(("shared",0),)+tuple((mode,n) for n in m.BUDGETS if n for mode in m.MODES)
def name(k):return f"{k[0]}_{k[1]}"
def sources():
    (train,_,_,_),_=v36.data_sets()
    records=[z for z in train if z["domain"]!="OpenBMI"]
    rows=wbcic.manifest(wbcic.CACHE)
    records +=[v36.tag(wbcic.load(wbcic.CACHE,p,rows),"WBCIC-SHU") for p in range(1,7)]
    return records
def openbmi_pairs(ids):
    digest=ob.digest_rows(ob.NEW_MANIFEST)
    return [(v36.tag(ob.load_cache(ob.CACHE,p,1,digest)[0],"OpenBMI"),v36.tag(ob.load_cache(ob.CACHE,p,2,digest)[0],"OpenBMI")) for p in ids]
def wang_pairs():
    z={(p,run):wang.load(wang.CACHE,p,run,rs) for _,p,run,rs in wang.rows()}
    return [(z[p,"s1_calibration"],z[p,"s2_feedback"]) for p in range(1,16)]
def baseline(s,ok):
    return prior.direct(s,ok,.70,.65,.50)
def records(source,pairs,keys=KEYS):
    res={name(k):[] for k in keys}
    for day1,day2 in pairs:
        if (day1["domain"],day1["p"])!=(day2["domain"],day2["p"]) or int(day1["day"])!=1 or int(day2["day"])!=2:raise ValueError("Invalid cross-date pair")
        shared1=source.score(day1);shared2=source.score(day2)
        keep=np.ones(len(day2["y"]),bool)
        if day2["domain"]=="Wang2025":
            # Same first unlabeled reference window excluded from ALL comparisons.
            keep=~np.isin(day2["trial"],np.unique(day2["trial"])[:wang.EARLY])
        ok=m.usable(day2)[keep];base=baseline(shared2[keep],ok)
        for k in keys:
            mode,n=k
            if n:
                p=m.Personal(source,day1,n,mode,shared1);s=p.score(source,day2,shared2)
                details=dict(trials=p.labeled,good_trials=p.good_trials,segments=p.valid_segments,enabled=p.enabled)
            else:s=shared2;details=dict(trials=0,good_trials=0,segments=0,enabled={a:False for a in m.STAGES})
            res[name(k)].append(dict(domain=day2["domain"],person=day2["p"],y=day2["y"][keep],ok=ok,base=base,stable=s[keep],aligned=shared2[keep],
                                     details=details))
    return res
def apply_verifiers(cal,groups):
    ver={k:prior.ErrorVerifier(v) for k,v in cal.items()}
    for group in groups:
        for k,r in group.items():
            for a in r:a["verify"]=ver[k].score(a)
    return ver
def direct(r,guard=None):
    if guard is None:return prior.direct(r["stable"],r["ok"],.70,.65,.50)
    a,b,c,d=guard
    return prior.direct(r["stable"],r["ok"],a,b,c,r["verify"],d)
def candidate(r,par):
    out=r["base"].copy();out[~r["ok"]]=-1
    if par is not None:
        p=direct(r,par);q=(out==-1)&(p>0);out[q]=p[q]
    return out
def changes(records,params):
    out={f"{j}->{k}":dict(added=0,removed=0,people=0,people_new=0) for j in m.CLASSES for k in (1,2)}
    for r in records:
        p=candidate(r,params);b=r["base"];y=r["y"]
        for j in m.CLASSES:
            for k in (1,2):
                q=y==j;a=int((q&(p==k)&(b!=k)).sum());v=int((q&(p!=k)&(b==k)).sum());z=out[f"{j}->{k}"]
                z["added"]+=a;z["removed"]+=v;z["people"]+=int(q.any());z["people_new"]+=int(a>0)
    return out
def eligible(d):
    g=[d["1->1"]["added"]-d["1->1"]["removed"],d["2->2"]["added"]-d["2->2"]["removed"]]
    return min(g)>=0 and sum(g)>0 and all(v["added"]==0 for k,v in d.items() if k not in ("1->1","2->2"))
def select(records):
    fit=[]
    for p in GRID:
        d=changes(records,p)
        if eligible(d):fit.append((d["1->1"]["added"]+d["2->2"]["added"],p))
    return dict(params=list(max(fit)[1]) if fit else None,eligible=len(fit))
def counts(records,ps):
    out={}
    for j,cls in m.CLASSES.items():
        t=l=r=0
        for a,p in zip(records,ps):
            q=a["y"]==j;t+=int(q.sum());l+=int((q&(p==1)).sum());r+=int((q&(p==2)).sum())
        out[cls]=dict(total=t,left=l,right=r,rejected=t-l-r)
    return out
def hand_auc(r):
    q=r["ok"]&np.isin(r["y"],(1,2));return met.binary_auc(r["y"][q]==2,r["stable"][q,1])
def summary(rs,lock):
    auc={k:[] for k in ("motion","hand","target_other","target_tongue","verifier")}
    bal=[];hc=dict(correct=0,wrong=0,correct_vetoed=0,wrong_vetoed=0)
    for r in rs:
        y=r["y"];ok=r["ok"];s=r["stable"];hand=ok&np.isin(y,(1,2));mov=ok&(y>0);tongue=ok&np.isin(y,(1,2,7))
        auc["motion"].append(met.binary_auc(y[ok]>0,s[ok,0]))
        auc["hand"].append(hand_auc(r))
        auc["target_other"].append(met.binary_auc(y[mov]<=2,s[mov,2]))
        auc["target_tongue"].append(met.binary_auc(y[tongue]<=2,s[tongue,2]))
        if (hand&(y==1)).any() and (hand&(y==2)).any():bal.append(float(((s[hand&(y==1),1]<.5).mean()+(s[hand&(y==2),1]>=.5).mean())/2))
        p=prior.direct(s,ok,.70,.70,.5);hit=p>0;cor=hit&(p==y);err=hit&(p!=y)
        v=prior.direct(s,ok,.70,.70,.5,r["verify"],.65)
        hc["correct"]+=int(cor.sum());hc["wrong"]+=int(err.sum());hc["correct_vetoed"]+=int((cor&(v==-1)).sum());hc["wrong_vetoed"]+=int((err&(v==-1)).sum())
        auc["verifier"].append(met.binary_auc(cor[hit],r["verify"][hit,p[hit]-1]))
    d=changes(rs,lock["params"])
    return dict(auc={k:met.aggregate(v) for k,v in auc.items()},balanced_accuracy=met.aggregate(bal),
        calibration=dict(labeled_trials=sum(r["details"]["trials"] for r in rs),quality_valid_annotated_trials=sum(r["details"]["good_trials"] for r in rs),
                         total_valid_segments=sum(r["details"]["segments"] for r in rs),enabled={k:sum(r["details"]["enabled"][k] for r in rs) for k in m.STAGES}),
        direct=counts(rs,[direct(r) for r in rs]),guarded=counts(rs,[direct(r,FIXED) for r in rs]),
        recovery=counts(rs,[candidate(r,lock["params"]) for r in rs]),high_confidence=hc,
        screen=dict(changes=d,passed=bool(lock["params"] is not None and eligible(d)),promoted=False))
def paired_hand(rs,ref):
    """Descriptive participant-clustered bootstrap of median within-person AUC delta."""
    vals=[]
    for a,b in zip(rs,ref):
        if (a["domain"],a["person"])!=(b["domain"],b["person"]):raise ValueError("Mismatched paired person")
        x,y=hand_auc(a),hand_auc(b)
        if x is not None and y is not None:vals.append(x-y)
    if not vals:return dict(people=0,median=None,lower=None,upper=None,improved=0)
    v=np.array(vals);rng=np.random.default_rng(39)
    q=np.median(rng.choice(v,(2000,len(v)),replace=True),axis=1)
    l,u=np.quantile(q,[.025,.975])
    return dict(people=len(v),median=float(np.median(v)),lower=float(l),upper=float(u),improved=int((v>0).sum()))

def minimum(rs,threshold=.70):
    # Hindsight descriptive learning curves only; not an online budget selector.
    r=[rs["shared_0"]]+[rs[name(("personal_spatial",n))] for n in m.BUDGETS[1:]]
    out={str(k):0 for k in m.BUDGETS};out["not_reached"]=0;out["no_auc"]=0
    for group in zip(*r):
        a=[hand_auc(x) for x in group]
        if all(x is None for x in a):out["no_auc"]+=1;continue
        hit=next((n for n,v in zip(m.BUDGETS,a) if v is not None and v>=threshold),None)
        out["not_reached" if hit is None else str(hit)]+=1
    return dict(threshold=threshold,mode="personal_spatial",first_budget=out)
def run(report=REPORT,exploratory=False):
    keys=KEYS+tuple((m.EXPLORATORY,n) for n in m.BUDGETS[1:]) if exploratory else KEYS
    t=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    train=sources();source=m.Shared(train)
    print("SHARED",source.decoder.training_counts,flush=True)
    cal=records(source,openbmi_pairs(CAL),keys);dev=records(source,openbmi_pairs(DEV),keys)
    ver=apply_verifiers(cal,[dev])
    locks={k:select(v) if k!="shared_0" else dict(params=None,eligible=0) for k,v in dev.items()}
    lock=dict(training=source.decoder.training_counts,source_segments=sum(int(m.usable(z).sum()) for z in train if prior.usable(z)),
              budgets=list(m.BUDGETS),modes=list(m.MODES)+([m.EXPLORATORY] if exploratory else []),cal=list(CAL),dev=list(DEV),audit=list(AUDIT),wang_people=15,
              selection=locks,grid=len(GRID),calibration="first N motor trial IDs, paired no-cue proxies included if available; invalid trials not replaced; no day2 labels fitted")
    f=report/"frozen_policy.json"
    if f.exists() and json.loads(f.read_text())!=lock:raise ValueError("Frozen protocol changed")
    f.write_text(json.dumps(lock,indent=2)+"\n");print("LOCK",lock,flush=True)
    result=dict(version="3.9.0",lock=lock,groups={},release=False,exploratory=exploratory)
    # Target labels used only for offline reporting after all selection.
    for label,pairs in (("OpenBMI_audit",openbmi_pairs(AUDIT)),("Wang2025_external",wang_pairs())):
        a=records(source,pairs,keys)
        for k,rs in a.items():
            for r in rs:r["verify"]=ver[k].score(r)
        ref=a["shared_0"]
        result["groups"][label]=dict(people=len(ref),segments=sum(len(r["y"]) for r in ref),quality_rejected=sum(int((~r["ok"]).sum()) for r in ref),
                                     minimum=minimum(a),methods={k:dict(summary(v,locks[k]),paired_hand=paired_hand(v,ref)) for k,v in a.items()})
        print("EVALUATED",label,{k:(v["auc"]["hand"]["median"],v["auc"]["target_other"]["median"]) for k,v in result["groups"][label]["methods"].items()},flush=True)
    result["seconds"]=round(time.monotonic()-t,2)
    (report/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path);p.add_argument("--exploratory",action="store_true");a=p.parse_args();run(a.report or (REPORT/"exploratory" if a.exploratory else REPORT),a.exploratory)
if __name__=="__main__":main()
