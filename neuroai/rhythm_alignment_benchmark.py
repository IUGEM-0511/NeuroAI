"""v6.7 source-separated offline experimental benchmark."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from . import cognitive_evidence as ce, rhythm_alignment as ra, rhythm_alignment_data as rd
from . import module_transfer as old
from .delayed_intent_benchmark import lock

FIT=[("mi",p,d) for p in (2,4,5) for d in (1,2)]+[(t,p,0) for t in ("ssvep","p300") for p in (2,4,5)]+[("external",p,d) for p in (94,95,96,97) for d in (4,6,8,10,12,14)]
EXT_CAL=(4,6,8);EXT_TEST=(10,12,14)
HELD_EXTERNAL=(80,81,82,83);HELD_DREYER=(1,2,3,4);HELD_COG=(3,9)
GRID=tuple(itertools.product((.50,.55,.60,.65),(.52,.55,.60,.65),(.50,.55,.60)))
POLICY=dict(version="6.7.0",release=False,fit=FIT,tune={"native":7,"external":103,"cognitive":7},
    check={"native":8,"external":104,"cognitive":8},held={"external":HELD_EXTERNAL,"dreyer":HELD_DREYER,"ssvep_p300":HELD_COG},
    ext_cal=EXT_CAL,ext_test=EXT_TEST,dreyer_cal=(1,2),dreyer_test=(3,4),cognitive_cal=0,cognitive_test=1,
    reference="Independent raw-channel checks. Absolute log and relative-band powers in 6–30 Hz; rolling two preceding 1s windows; event reference two fully preceding 1s windows ending at min(window start, event onset); hybrid concatenates all three. All reference times finish before current window. Event timing is cue-conditioned, not an online intention marker. Reference may include ongoing tasks, and is not assumed to be clean rest. Two valid reference windows required.",
    fit_rules="Class/domain/kind/person/record balanced logistic models, regularized and independently trained. Primary central and cognitive heads, separately trained pair/lite alternatives, separate lateral direction. No reconstructed channels. No test normalization or feature learning.",
    calibration="5/10/20 whole-group nested quotas, chronological earlier records only; direction total hand trials split L/R; motion N hand plus N non-target groups; cognition N negative groups only with bounded source-negative-centroid alignment. No quality-based sample replacement. Negative conditions within trial are not independent observations. <2 usable per required class => source fallback. Cognitive negative-only session calibration has no same-person motor data; never link identities across dataset exports.",
    historical_cognitive="Known native/SSVEP/P300 numerical subject blocks disjoint. For historical cognitive groups use first half source event groups for calibration and remaining half for challenge. Held cognitive tests use only earlier session 0, later session 1. Native date1 calibration/date2 test. No later data in profiles.",
    independent_selection="Module proposals selected on historical common-support AUROC gain >=.01, independently confirmed on check. Cognitive support on non-target windows cannot increase in any kind on either split. All arms retained as diagnostic. Commands: matched absolute source strict baseline (not v6.6 released model), rescue-only independent witness thresholds; no new paired window/trial errors or lost correct window/trial plus strict gain separately tune/check. Do not select held outputs.",
    denominators="All recorded decision windows, even invalid. Complete hand trials: native/external four 1s windows and Dreyer three late 1s windows after cue; require three concordant and no opposite. Held cognitive labels are nonmotor task assignments, not proof of unobserved intent. Confidence scores not safety guarantees.",
    exclusions="Integrity/clock/label/montage failures exclude entire held subject/task before scoring; do not substitute subjects or tune from held performance. Source errors separately logged.",
    grid=GRID)

def load_wait(task,p,s,cache,prepare,wait=300):
    deadline=time.monotonic()+wait
    while True:
        try:return rd.load(task,p,s,cache,False)
        except FileNotFoundError:
            if time.monotonic()>=deadline:
                if prepare:return rd.load(task,p,s,cache,True)
                raise
            time.sleep(2)

def assemble(plan,cache,prepare):
    rows=[];meta={}
    for task,p,s in plan:
        r,m=load_wait(task,p,s,cache,prepare,wait=300 if not prepare else 0);rows.append(r);meta[f"{task}-{p}-{s}"]=m
    return ce.combine(rows),meta

def group(task,p,cal_sessions,test_sessions,cache,prepare):
    cal,cm=assemble([(task,p,s) for s in cal_sessions],cache,prepare)
    test,tm=assemble([(task,p,s) for s in test_sessions],cache,prepare)
    if set(cal["record"])&set(test["record"]):raise ValueError("calibration/test record overlap")
    return test,cal,{**cm,**tm}

def cognitive_history(task,p,cache,prepare):
    r,meta=assemble([(task,p,0)],cache,prepare)
    tr=np.unique(r["trial"]);cut=tr[len(tr)//2];early=r["trial"]<cut
    if not early.any() or not (~early).any():raise ValueError("cognitive history split")
    return ce.subset(r,~early),ce.subset(r,early),meta

def history(p,ex,cache,prepare):
    a=[];m={}
    for t,person,cal,test in (("mi",p,(1,),(2,)),("external",ex,EXT_CAL,EXT_TEST)):
        z,c,s=group(t,person,cal,test,cache,prepare);a.append((z,c));m.update(s)
    for t in ("ssvep","p300"):
        z,c,s=cognitive_history(t,p,cache,prepare);a.append((z,c));m.update(s)
    return a,m

def score(st,groups):
    rr=[];out={};audits={}
    for r,c in groups:
        # Calibration and test must not share windows or future records.
        testkeys=set(zip(r["record"],r["start"]));calkeys=set(zip(c["record"],c["start"]))
        if testkeys&calkeys:raise ValueError("test window reused in calibration")
        shared=set(r["record"])&set(c["record"])
        if shared:
            for rec in shared:
                if c["start"][c["record"]==rec].max()>=r["start"][r["record"]==rec].min():raise ValueError("calibration not earlier")
        elif c["session"].max()>=r["session"].min():raise ValueError("calibration session not earlier")
        if len(set(r["person"]))!=1 or set(r["person"])!=set(c["person"]) or set(r["domain"])!=set(c["domain"]):raise ValueError("personal identity across exports not established")
        rr.append(r);z,meta=st.predict(r,c);audits[str(r["record"][0])]=meta
        for k,v in z.items():out.setdefault(k,[]).append(v)
    return ce.combine(rr),{k:np.concatenate(v) for k,v in out.items()},audits

def route(r,scores,selection,grid=GRID):
    b=ra.strict(ra.base_scores(scores));s=ra.selected_scores(scores,selection);y=r["y"]
    out=[]
    for t in grid:
        c=old.rescue(b,ra.candidate(s,*t))
        new=int(((c>0)&(c!=y)&(c!=b)).sum());gain=int(((c==y)&(y>0)&(b!=y)).sum())
        passed=ra.compare(r,b,c)["pass_risk"] if new==0 and gain else False
        out.append(dict(thresholds=list(t),new_errors=new,gained_correct=gain,pass_risk=bool(passed)))
    allowed=[v for v in out if v["pass_risk"]]
    p=max(allowed,key=lambda v:(v["gained_correct"],sum(v["thresholds"]))) if allowed else None
    return p,out

def decision(scores,select,route):
    base=ra.strict(ra.base_scores(scores))
    if route is None:return base.copy()
    return old.rescue(base,ra.candidate(ra.selected_scores(scores,select),*route["thresholds"]))

def evaluate(r,scores,select,selected):
    b=ra.strict(ra.base_scores(scores));p=decision(scores,select,selected)
    z={"baseline":b,"selected":p}
    for mode,n in ra.ARMS:
        ss={k:ra.stage(scores,mode,n,k) for k in ra.STAGES}
        z[f"strict_{mode}_{n}"]=ra.strict(ss)
    z["illustrative_independent"]=ra.candidate(ra.selected_scores(scores,select),.55,.55,.50)
    return dict(metrics=ra.metrics(r,scores),risk={k:ra.compare(r,b,v) for k,v in z.items()}),z

def run(out,cache,prepare):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    fit,fm=assemble(FIT,cache,prepare);st=ra.Study().fit(fit)
    print("FIT",len(fit["y"]),flush=True)
    history_scores=[];historical=[]
    for p,ex in ((7,103),(8,104)):
        groups,m=history(p,ex,cache,prepare);r,s,a=score(st,groups);history_scores.append((r,s))
        historical.append(dict(sources=m,calibration=a,metrics=ra.metrics(r,s)))
    t,ts=history_scores[0];c,cs=history_scores[1]
    select=ra.select_modules(historical[0]["metrics"],historical[1]["metrics"])
    prop,grid=route(t,ts,select)
    cb=ra.strict(ra.base_scores(cs));chk=ra.compare(c,cb,decision(cs,select,prop))
    selected=prop if prop and chk["pass_risk"] else None
    freeze=dict(fit_sources=fm,fit_windows=len(fit["y"]),models={f"{m}:{k}":v.metadata() for (m,k),v in st.heads.items()},
                history=historical,module_selection=select,risk_proposal=prop,tune_grid=grid,check_risk=chk,selected_route=selected)
    lock(out/"freeze.json",freeze);print("FREEZE",select,"route",selected,flush=True)
    held={};exclusions={}
    cohorts=[("external",[( "external",p,EXT_CAL,EXT_TEST) for p in HELD_EXTERNAL]),
             ("dreyer",[("dreyer",p,(1,2),(3,4)) for p in HELD_DREYER]),
             ("cognitive",[(t,p,(0,),(1,)) for t in ("ssvep","p300") for p in HELD_COG])]
    for name,plan in cohorts:
        g=[];src={};excluded={}
        for task,p,cal,test in plan:
            try:
                a,b,m=group(task,p,cal,test,cache,prepare);g.append((a,b));src.update(m)
            except (ValueError,FileNotFoundError,OSError) as e:
                excluded[f"{task}-{p}"]=f"{type(e).__name__}: {e}";print("SOURCE EXCLUSION",task,p,str(e),flush=True)
        exclusions[name]=excluded
        if not g:continue
        r,s,au=score(st,g);v,z=evaluate(r,s,select,selected)
        v.update(sources=src,calibration=au,excluded=excluded,per_person={})
        for domain in np.unique(r["domain"]):
            for p in np.unique(r["person"][r["domain"]==domain]):
                q=(r["domain"]==domain)&(r["person"]==p)
                sub=ce.subset(r,q);ss={k:a[q] for k,a in s.items()}
                pmetrics,_=evaluate(sub,ss,select,selected)
                v["per_person"][f"{domain}-{p}"]=pmetrics
        lock(out/f"{name}.json",v)
        np.savez_compressed(out/f"{name}-checkpoint.npz",**r,**{f"score_{k}":a for k,a in s.items()},**{f"command_{k}":a for k,a in z.items()})
        held[name]=dict(metrics=v["metrics"],risk=v["risk"],exclusions=excluded)
        print("HELD",name,"windows",len(r["y"]),v["risk"]["selected"]["candidate"],flush=True)
    lock(out/"aggregate.json",dict(module_selection=select,route=selected,held=held,exclusions=exclusions))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.7.0"));p.add_argument("--cache",type=Path,default=Path("data/rhythm_v67/features"));p.add_argument("--prepare",action="store_true")
    a=p.parse_args();run(a.report,a.cache,a.prepare)
