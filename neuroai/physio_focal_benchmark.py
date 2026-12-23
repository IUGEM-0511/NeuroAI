"""Explicit post-audit exploratory local spatial contrast and veto ablation.

The original primary protocol is preserved. These additional candidates were
chosen after the primary audit was viewed; do not treat results as confirmation.
"""
import argparse,json
from pathlib import Path
import numpy as np
from . import physio_evidence as ph
from . import physio_evidence_benchmark as main
from . import physio_focal_data as focal
from . import personal_cognition_benchmark as b
from . import personal_cognition_data as old
from . import physio_evidence_data as fresh

POLICY=dict(status="exploratory after primary audit",spatial="physical local central-minus-neighbor voltage difference (not exact Laplacian)",methods=["focal","focal_verified","protected"],veto_min_score=.5,
            paired_validation=True,protected="freeze original baseline thresholds; only remove disagreeing windows; abstain if validation risk/paired check fails",release=False)

def paired_threshold(rows,base):
    m,_=b.audit(rows,base["motion"],base["direction"])
    if b.passes(m) and b.comparison(base["validation"],m)["no_increase"]:
        return dict(motion=base["motion"],direction=base["direction"],validation=m,totals=b.totals(m))
    m,_=b.audit(rows,1.01,1.01)
    return dict(motion=1.01,direction=1.01,validation=m,totals=b.totals(m))

def run(domain,report):
    prior=json.loads((report/f"{domain}_metrics.json").read_text());split=prior["split"];fit,val,test=[split[k] for k in ("fit","validation","audit")]
    h=domain=="shin_a";raw=old.records(domain) if domain!="net" else fresh.records(domain)
    original=main.people_for(domain,raw);aug=main.people_for(domain,focal.records(domain))
    base=ph.baseline_train(original,fit,h);heads=ph.train(aug,fit,"feat",h)
    base_t=prior["thresholds"]["baseline"];baseline_val=ph.baseline_predict(original,val,base)
    v,_=ph.predict(aug,val,"feat",heads);w,_=ph.predict(aug,val,"feat",heads,verified=True)
    p=ph.protect(baseline_val,w,.5)
    frozen={"focal":main.calibrate(v,h,base_t["validation"]),"focal_verified":main.calibrate(w,h,base_t["validation"]),"protected":paired_threshold(p,base_t)}
    lock=report/f"{domain}_focal_thresholds.json"
    if lock.exists() and json.loads(lock.read_text())!=frozen:raise ValueError("Changed exploratory freeze")
    lock.write_text(json.dumps(frozen,indent=2)+"\n")
    val=None
    a=ph.baseline_predict(original,test,base);v,_=ph.predict(aug,test,"feat",heads);w,_=ph.predict(aug,test,"feat",heads,verified=True)
    r={"focal":v,"focal_verified":w,"protected":ph.protect(a,w,.5)}
    results={}
    for n,z in r.items():
        s=main.summarize(z,frozen[n]);s["paired_risk"]=b.comparison(prior["methods"]["baseline"]["metrics"],s["metrics"]);results[n]=s
        print(domain,n,"audit",s["totals"],"budget",s["budget_pass"],"paired",s["paired_risk"]["no_increase"],flush=True)
    out=dict(policy=POLICY,domain=domain,thresholds=frozen,methods=results,release=False)
    (report/f"{domain}_focal_metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if domain=="net":
        negative=main.people_for("longrest",fresh.records("longrest"));nf=main.people_for("longrest",focal.records("longrest"));ids=list(negative)
        a=ph.baseline_predict(negative,ids,base,local=False);v,_=ph.predict(nf,ids,"feat",heads,local=False);w,_=ph.predict(nf,ids,"feat",heads,local=False,verified=True)
        rr={"focal":v,"focal_verified":w,"protected":ph.protect(a,w,.5)};res={}
        prior_long=json.loads((report/"longrest_metrics.json").read_text())
        for n,z in rr.items():
            s=main.summarize(z,frozen[n]);s["paired_risk"]=b.comparison(prior_long["results"]["baseline"]["metrics"],s["metrics"]);res[n]=s
            print("longrest",n,"episodes/hour",s["metrics"]["0"]["episodes_per_hour"],"budget",s["budget_pass"],flush=True)
        (report/"longrest_focal_metrics.json").write_text(json.dumps(dict(policy=POLICY,methods=res,release=False),indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("domain",choices=["shin_a","cmx","net"]);p.add_argument("--report",type=Path,default=Path("reports/v4.4.0"));a=p.parse_args();run(a.domain,a.report)
