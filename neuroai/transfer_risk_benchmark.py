"""v2.7: strict paired BNCI replay and separate new PhysioNet hand transfer test."""
import argparse,hashlib,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from . import crossfit_trust_benchmark as v26
from . import transfer_risk as tr
from .mi_dataset import fetch,load_people,manifest
from .command_data import download_dataset
from .adaptive_benchmark import fetch_rest_set
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .risk_fusion_benchmark import prep,MIX_REST,GATE_REST,AUDIT_REST
from .robust_activity_benchmark import rest_records
from .crossfit_trust import EXTRA_REST,trust_views
from .expert_fusion_benchmark import predict,CONDITIONS
from .protected_evidence import packed_records
from .protected_evidence_benchmark import evidence_records
from .trust_gain import reference
from .tiered_risk import direction_metrics
from .expert_fusion import EPOCHS
from .command_benchmark import write

CONTROL="benchmarks/v2.6.0/metrics.json"
CONTROL_COMMIT="47122be72ee347873158637a9581eb1e920f4b50"
COMPARED=("stable",*tr.METHODS)

def person_blocks(rows):
    return [tr.feature_rows([r for r in rows if r["person"]==s]) for s in sorted({r["person"] for r in rows})]

def bnci_block(row):
    # Only original/augmented T1–3 labeled windows; no T4/T5/T6 or E.
    return tr.feature_rows([r for r in row["records"] if r["run"]<=3])

class Extension:
    METHODS=tr.METHODS
    def __init__(self,source,source_bounds,external_blocks):
        self.source=source;self.bounds=source_bounds;self.external_blocks=external_blocks

    def view(self,q,model,policies,z,pooled):
        records=evidence_records(q,model);p=packed_records(records)
        base,occupied,_=reference(p,policies["baseline"]["matched_v22"],policies["recovery"][v26.REFERENCE],True)
        if not np.array_equal(base,z[v26.REFERENCE]["d"]):raise ValueError("Reference identity drift.")
        trust,support,_=trust_views(model["cross"],predict(model["heads"],q),q)["crossfit"]
        return dict(ok=q["ok"],strata=q["strata"],base=z["stable"]["d"],occupied=occupied,
            source=tr.scores(self.source,q["hand"],q["ok"]),pooled=tr.scores(pooled,q["hand"],q["ok"]),trust=trust,support=support)

    def calibrate(self,s,local,others,ts,rg,ra,model,policies):
        a=[bnci_block(r) for r in others];b=bnci_block(local)
        pooled=tr.fit_heads([*self.external_blocks,*a,b],[.45/len(self.external_blocks)]*len(self.external_blocks)+[.35/len(a)]*len(a)+[.20])
        def prepare(rows):
            out=[]
            for q in rows:
                z,_=v26.score(q,model,policies);r=self.view(q,model,policies,z,pooled)
                out.append({**r,**{k:q[k] for k in ("truth","trial","group")}})
            return out
        selection=prepare([r for r in ts if r["run"]==5]+rg)
        chosen,selection_stats=tr.select(selection)
        audit=prepare([r for r in ts if r["run"]==6]+ra)
        verified=tr.audit(audit,chosen,self.bounds)
        verified.update(selection=selection_stats,subject=s,training=dict(external=sum(len(y) for x,y in self.external_blocks),other_bnci=sum(len(y) for x,y in a),personal=len(b[1])))
        print("v2.7 new policy",s,json.dumps(verified),flush=True)
        return dict(pooled=pooled,policy=verified)

    def decisions(self,q,model,policies,z,ext):
        r=self.view(q,model,policies,z,ext["pooled"]);p=ext["policy"];b=r["base"]
        def get(k):
            if k is None:return b.copy()
            return tr.apply_add(b,tr.candidate(r,b,r["occupied"],r["source"],r["pooled"],r["trust"],r["support"],k))
        configs=(tr.EXPLORATORY,p["gate"] if p["empirical"] else None,p["gate"] if p["stat"] else None)
        return {m:dict(d=get(k),conflicts=z["stable"]["conflicts"]) for m,k in zip(self.METHODS,configs)}

    def summary(self,ext):return ext["policy"]

def cm3(y,d):
    return [[int(((y==c)&(d==k)).sum()) for k in (-1,0,1,2)] for c in (0,1,2)]

def external_eval(records,models):
    output={}
    for name,m in models.items():
        pred=[(r,tr.scores(m,r["hand"],r["ok"])) for r in records]
        curves=[]
        for q in tr.THRESHOLDS:
            y=np.concatenate([r["truth"] for r,a in pred]);d=np.concatenate([tr.external_decisions(a,q) for r,a in pred])
            t=y>=0;cm=np.asarray(cm3(y[t],d[t]));right=int(cm[2,3]);false_right=int(cm[:2,3].sum())
            people={}
            for c in (0,1):
                adverse=[]
                for s in sorted({r["person"] for r,a in pred}):
                    rows=[(r,a) for r,a in pred if r["person"]==s and (r["truth"]==c).any()]
                    if rows:adverse.append(any(((r["truth"]==c)&(tr.external_decisions(a,q)==2)).any() for r,a in rows))
                people[str(c)]={"n":len(adverse),"false_right":int(sum(adverse))}
            curves.append(dict(threshold=q,confusion=cm.tolist(),right_correct=right,right_total=int(cm[2].sum()),false_right=false_right,people=people,accepted=int(cm[:,2:].sum()),total=int(cm.sum())))
        output[name]=curves
    return output

def aggregate(folds,hist,source_bounds,ext_test,provenance,start):
    noise={}
    for k in CONDITIONS:
        old=hist["noise"][k]["methods"]["stable"];rs=[f[0][k] for f in folds]
        y=np.concatenate([r["y"] for r in rs]);b=np.concatenate([r["methods"]["stable"]["d"] for r in rs]);n=sum(r["n"] for r in rs)
        if len(y)!=hist["noise"][k]["quality_valid"] or n!=hist["noise"][k]["original_windows"]:raise ValueError("Control denominators changed.")
        methods={}
        for m in COMPARED:
            per=[r["methods"][m] for r in rs];d=np.concatenate([r["d"] for r in per]);e=direction_metrics(y,d);c=np.asarray(e["confusion"]);t={key:sum(p[key] for p in per) for key in v26.TRIAL_KEYS}
            pair=np.sum([p["pair_trials"] for p in per],axis=0)
            if m=="stable":
                assert e["confusion"]==old["direction"]["confusion"] and pair.tolist()==old["pair_trials"] and all(t[key]==old["trial"][key] for key in t)
            else:
                if ((b>=0)&(d!=b)).any() or ((b!=d)&(d!=2)).any():raise ValueError("Non-additive prediction change.")
            delta=c[:,2:]-np.asarray(old["direction"]["confusion"])[:,2:];delta[range(1,5),range(4)]=0
            subject_negative={}
            for true in (0,1,3,4):
                nsub=sum((r["y"]==true).any() for r in rs)
                adverse=sum(((r["y"]==true)&(r["methods"][m]["d"]==2)&(r["methods"]["stable"]["d"]!=2)).any() for r in rs)
                subject_negative[str(true)]=dict(n=int(nsub),people_with_extra_false_right=int(adverse))
            methods[m]=dict(direction=e,joint=policy_metrics(y,d,n),trial=t,pair_trials=pair.tolist(),changes=v26.changes(y,b,d,np.ones(len(y),bool)).tolist(),extra_wrong_pair=delta.tolist(),extra_wrong_pair_trials=(pair-np.asarray(old["pair_trials"])).tolist(),emitted_false_by_class=(c[:,2:].sum(0)-np.diag(c[1:,2:])).tolist(),subject_negative=subject_negative)
        noise[k]=dict(original_windows=n,quality_valid=len(y),methods=methods)
    rest={}
    for eye,key in (("eyes_open","1"),("eyes_closed","2")):
        rs=[f[1][key] for f in folds];old=hist["external_rest_test"][eye];n=sum(r["n"] for r in rs);valid=sum(r["valid"] for r in rs)
        assert n==old["model_windows"] and valid==old["quality_valid"]
        m={}
        for name in COMPARED:
            z={k:sum(r["methods"][name][k] for r in rs) for k in ("active","accepted","active_bouts","recordings_with_active","conflicts")}
            z["by_class"]=np.sum([r["methods"][name]["by_class"] for r in rs],axis=0).tolist()
            if name=="stable":assert all(z[k]==old["methods"]["stable"][k] for k in z)
            m[name]=z
        rest[eye]=dict(model_windows=n,quality_valid=valid,methods=m)
    return dict(version="2.7.0",control_commit=CONTROL_COMMIT,control_sha256=hashlib.sha256(Path(CONTROL).read_bytes()).hexdigest(),
        participants=9,conditions=CONDITIONS,additional_dataset=dict(train_people=list(tr.TRAIN),audit_people=list(tr.AUDIT),test_people=list(tr.TEST),runs=list(tr.RUNS),recordings=len(provenance["records"]),bytes=sum(r["bytes"] for r in provenance["records"])),source_audit=source_bounds,
        bound=dict(method="one-sided Clopper-Pearson on independent subject any-event indicators; Bonferroni across 6 fixed thresholds x 2 source negative classes",alpha_per_bound=tr.ALPHA,family_alpha=.05,external_budget=tr.EXTERNAL_BUDGET,
          limitations="Exchangeability of independent source-domain people assumed; not a same-subject trial bound, not calibrated probabilities, not a zero-risk certificate or guarantee of BNCI risk. Source audit observes idle/left only. No inference from overlapping windows or correlated outer BNCI models."),
        policies=[f[2]["extension"] for f in folds],noise=noise,external_rest_test=rest,external_held_imagery=ext_test,timings=dict(wall_seconds=perf_counter()-start))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",default="data");ap.add_argument("--preloaded",action="store_true");ap.add_argument("--workers",type=int,default=3);ap.add_argument("--output",default="reports/v2.7.0/metrics.json");a=ap.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);start=perf_counter()
    hist=json.loads(Path(CONTROL).read_text());assert hist["version"]=="2.6.0"
    if not a.preloaded:download_dataset(a.cache,"a");fetch_rest_set(a.cache,EXTRA_REST+TRAIN_REST+VALID_REST+TEST_REST);fetch(a.cache)
    with ThreadPoolExecutor(max_workers=a.workers) as p:rows=list(p.map(lambda s:prep(a.cache,s,extra_features=True),range(1,10)))
    rt=rest_records(a.cache,TRAIN_REST);rm=rest_records(a.cache,MIX_REST);rg=rest_records(a.cache,GATE_REST);ra=rest_records(a.cache,AUDIT_REST);re=rest_records(a.cache,TEST_REST);extra=rest_records(a.cache,EXTRA_REST)
    with ThreadPoolExecutor(max_workers=min(a.workers,3)) as p:group_results=list(p.map(lambda g:v26.grouped_donors(rows,g,rt,EPOCHS),range(3)))
    donors={k:v for g in group_results for k,v in g.items()}
    # Source model fit before source audit (held people); no external test read yet.
    train=load_people(a.cache,tr.TRAIN);blocks=person_blocks(train);source=tr.fit_heads(blocks,[1/len(blocks)]*len(blocks))
    aud=load_people(a.cache,tr.AUDIT);bounds=tr.source_audit(aud,source)
    print("External source audit frozen",json.dumps(bounds),flush=True)
    extension=Extension(source,bounds,blocks)
    with ThreadPoolExecutor(max_workers=a.workers) as p: folds=list(p.map(lambda s:v26.fold(a.cache,rows,s,rt,rm,rg,ra,re,extra,donors,EPOCHS,extension),range(1,10)))
    # Separate zero-personalization held external test, no threshold search.
    bnci=[bnci_block(r) for r in rows];native=tr.fit_heads(bnci,[1/len(bnci)]*len(bnci));combined=tr.fit_heads([*bnci,*blocks],[.5/len(bnci)]*len(bnci)+[.5/len(blocks)]*len(blocks))
    test=load_people(a.cache,tr.TEST);ext=external_eval(test,dict(bnci_only=native,physionet_only=source,combined=combined))
    prov=manifest(a.cache)
    d=aggregate(folds,hist,bounds,ext,prov,start)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d);write(out.parent/"imagery_manifest.json",prov)
    print("Complete v2.7",d["timings"],flush=True)
    for k,r in d["noise"].items():
        print(k,[(m,z["direction"]["correct"],z["direction"]["by_class"]["2"]["correct"],z["emitted_false_by_class"][1],z["changes"]) for m,z in r["methods"].items()],flush=True)
    print("External rest", {k:{m:z["active"] for m,z in r["methods"].items()} for k,r in d["external_rest_test"].items()},flush=True)
    print("External held imagery", {m:next(z for z in rr if z["threshold"]==.7) for m,rr in ext.items()},flush=True)
if __name__=="__main__":main()
