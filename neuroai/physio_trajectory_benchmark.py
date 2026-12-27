"""v7.0 predeclared historical fit/tune/confirm and new real held recordings."""
import argparse,itertools,json
from sklearn.metrics import roc_auc_score
from pathlib import Path
import numpy as np
from . import physio_trajectory as pt,physio_trajectory_data as data
from . import same_phase as sp,baseline_reliability as br,rhythm_alignment as ra
from . import rhythm_alignment_benchmark as oldbench
from .delayed_intent_benchmark import lock

FIT={"scherer":(1,2,4,5),"bnci":(2,3,5,6),"external":(89,90,91)}
TUNE={"scherer":(3,),"bnci":(7,),"external":(84,85)}
CHECK={"scherer":(6,),"bnci":(8,),"external":(86,87)}
HELD={"scherer":(7,8,9),"external":(67,68,69)}
RUNS=(4,6,8,10,12,14);SEEDS=(7001,7002,7003)
GRID=tuple(itertools.product((.55,.65,.75),(.35,.45,.55),(.50,.60),(.05,.15)))
POLICY=dict(version="7.0.0",fit=FIT,tune=TUNE,check=CHECK,held=HELD,external_runs=RUNS,
    source_baseline=oldbench.FIT,permutation_seeds=SEEDS,grid=GRID,
    fit_description="All two-date historical fit Scherer/BNCI; all six historical external MI runs. New Scherer subjects 7-9 never used previously, EEGMMIDB 67-69 new active recordings; prior rest cohorts may include these identities.",
    partition="Scherer first-date chronological 60/40 whole trials then second-date test. BNCI first 3 vs last 3 runs of date one, date two confirm/tune. External 4/6 calibrate, 8/10 validate, 12/14 test, not proven independent dates. No held outcome selects model or risk.",
    features="Nine measured FC/C/CP channels; three local vertical waveform derivations; five log-power bands. Absolute, event-relative, two causal temporal differences, topology and pre-only. No future windows or metadata indicators in neural features. Cue anchors are protocol inputs, not latent intention. Post interval is diagnostic only.",
    classes="Separate left/right/feet and hand-target heads; independent motor vs ordinary cognition trained only on Scherer right-hand/feet vs WORD/SUB/NAV. Both-hand/tongue competing motor, never ordinary cognition; rest included in external risk, not active discrimination. Unsupported strata undefined.",
    selection="Each head per-person shared or 10+10 whole-trial profile; earlier validation matched person/phase AUC improvement >=.025 vs shared absolute, coverage each class >=75%, gap <=15pp; relative contrast stable in >=1 predeclared Mu/Beta band. Independent reference gate robust own earlier mean and pair differences.",
    controls="Phase-only, measured reference availability, reference gate, pre-reference-only trained head; 3 recording-local whole-active-trial label-permutation fit controls (rest fixed) and artificial channel mirror. None enters selection or commands. Phase/trial matching does not remove cue semantics or external task-run confounds.",
    risk="Legacy v6.7 strict baseline (same as v6.9 operational fallback); rescue only abandoned windows with 3 independent effector heads, hand score, motor-vs-cognition score and foot veto. Tune/check zero new error/lost correct windows and trials, positive gain. No operating defaults changed.",exclusions="Verified source missing, source rate/schema or hash failure only; no held substitutions. Raw EEG and subject scores private.")

def load(d,p,runs,cache,bnci_root,prepare=False):
    rows=[];meta={}
    for s in runs:
        try:r,m=data.cache_one(d,p,s,cache,prepare,bnci_root)
        except (OSError,ValueError,KeyError) as e:raise SourceIntegrityError(f"{d}-{p}-{s}: {type(e).__name__}: {e}") from e
        rows.append(r);meta[f"{d}-{p}-{s}"]=m
    return data.concat(rows),meta
class SourceIntegrityError(Exception):pass

def fit_rows(cache,bnci_root,prepare):
    rows=[];meta={}
    for d,pp in FIT.items():
        for p in pp:
            r,m=load(d,p,RUNS if d=="external" else (0,1),cache,bnci_root,prepare);rows.append(r);meta.update(m)
    return data.concat(rows),meta

def split(d,p,cache,bnci_root,prepare):
    if d=="external":
        a,am=load(d,p,(4,6),cache,bnci_root,prepare);v,vm=load(d,p,(8,10),cache,bnci_root,prepare);t,tm=load(d,p,(12,14),cache,bnci_root,prepare);return a,v,t,{**am,**vm,**tm}
    first,am=load(d,p,(0,),cache,bnci_root,prepare)
    if d=="scherer":a,v=sp.prior_split(first)
    else:
        from .cognitive_evidence import subset
        a=subset(first,first["trial"]<600);v=subset(first,first["trial"]>=600)
        if not len(a["y"]) or not len(v["y"]) or set(a["record"])&set(v["record"]):raise ValueError("BNCI historical split")
    t,tm=load(d,p,(1,),cache,bnci_root,prepare)
    if set(a["record"])&set(t["record"]) or set(v["record"])&set(t["record"]):raise ValueError("held date leakage")
    return a,v,t,{**am,**tm}

def candidate(s,route):
    b=s["base_command"]
    if route is None:return b.copy()
    hand,foot,motor,margin=route
    l,r,f,h,m=(s[x+"_selected"] for x in ("left","right","feet","hand","motor"))
    q=np.isfinite(l)&np.isfinite(r)&np.isfinite(f)&np.isfinite(h)&np.isfinite(m)
    q &= (np.maximum(l,r)>=hand)&(h>=hand)&(f<=foot)&(m>=motor)&(abs(l-r)>=margin)
    c=np.where(q,np.where(l>r,1,2),0)
    return np.where(b!=0,b,c)

def choose_route(r,s):
    audit=[]
    for route in GRID:
        b=s["base_command"];c=candidate(s,route);y=r["y"]
        new=int(((c>0)&(c!=y)&(c!=b)).sum());gain=int(((c==y)&(y>0)&(c!=b)).sum())
        # Full trial audit only for candidates passing cheap strict window screen.
        ok=new==0 and gain>0 and ra.compare(r,b,c)["pass_risk"]
        audit.append(dict(route=list(route),new=new,gain=gain,passed=bool(ok)))
    good=[x for x in audit if x["passed"]]
    return max(good,key=lambda x:(x["gain"],x["route"][0],-x["route"][1],x["route"][2],x["route"][3])) if good else None,audit

def base(st,r):
    a={k:br.source_stage(st,r,k) for k in ra.STAGES}
    return ra.strict(a),a["motor"],a["direction"]

def compact(r):
    return {k:r[k] for k in ("y","kind","task","record","trial","person","domain","session","start","phase","current","reference","post")}

def cohort(plan,st,models,shuffles,cache,bnci_root,prepare=False,allow_exclusions=False):
    rr=[];ss=[];audit={};sources={};excluded={}
    for d,pp in plan.items():
        for p in pp:
            key=f"{d}-{p}"
            try:a,v,t,meta=split(d,p,cache,bnci_root,prepare)
            except SourceIntegrityError as e:
                if not allow_exclusions:raise
                excluded[key]=str(e);print("EXCLUDED",key,e,flush=True);continue
            # First-date calibration and validation only. Scoring never uses held task labels.
            s,selection=pt.score(models,a,v,t)
            s["base_command"],s["legacy_motor"],s["legacy_direction"]=base(st,t)
            prof=pt.reference_profile(a)
            for seed,m in shuffles.items():
                for head in pt.HEADS:s[f"{head}_permuted_{seed}"]=m[(head,"trajectory")].predict(t,profile=prof)
            rr.append(compact(t));ss.append(s);sources.update(meta);audit[key]=selection
            print("PERSON",key,len(t["y"]),{k:v["choice"] for k,v in selection.items()},flush=True)
    if not rr:return None,None,dict(excluded=excluded)
    return data.concat(rr),{k:np.concatenate([s[k] for s in ss]) for k in ss[0]},dict(selection=audit,sources=sources,excluded=excluded)

def physiology(r):
    out={};delta=r["current"]-r["reference"];post=r["post"]-r["reference"]
    # Macro across persons. Explicit band labels: Mu 8-12, high-Beta 16-30.
    def bands(x):return np.stack([x[:,3:6,1],x[:,3:6,3:5].mean(2)],axis=-1)
    z=bands(delta);u=bands(post)
    for task in sorted(set(r["task"])-{"rest"}):
        out[task]={}
        for ph in (0,1,2,3,4):
            a=u if ph==4 else z;phase=3 if ph==4 else ph
            q=(r["task"]==task)&(r["phase"]==phase)&np.isfinite(a).all((1,2));means=[]
            for d in np.unique(r["domain"][q]):
                for p in np.unique(r["person"][q&(r["domain"]==d)]):
                    k=q&(r["domain"]==d)&(r["person"]==p);means.append(a[k].mean(0))
            out[task][str(ph)]=dict(n=int(q.sum()),people=len(means),mean_log_change=np.mean(means,0).tolist() if means else None)
        # Negative = greater contralateral or central reduction. Not an assumed label criterion.
        q=(r["task"]==task)&np.isfinite(z).all((1,2))&np.isin(r["phase"],range(4))
        if task in ("left","right","feet"):
            x=z[:,2]-z[:,0] if task=="left" else z[:,0]-z[:,2] if task=="right" else z[:,1]-(z[:,0]+z[:,2])/2
            out[task]["contrast"]=dict(n=int(q.sum()),mean=x[q].mean(0).tolist() if q.any() else None,negative_fraction=(x[q]<0).mean(0).tolist() if q.any() else None)
    return out

def mirror_audit(r,s):
    q=np.isin(r["task"],("left","right"))
    l,ri,lm,rm=(s[k] for k in ("left_selected","right_selected","left_mirror","right_mirror"))
    q &= np.isfinite(l)&np.isfinite(ri)&np.isfinite(lm)&np.isfinite(rm)
    if not q.any():return dict(n=0)
    # Does the relative lateral score flip under artificial physical channel swap?
    return dict(n=int(q.sum()),flip_fraction=float(((l[q]-ri[q])*(lm[q]-rm[q])<0).mean()))

def summary(r,s,route):
    res=dict(windows=len(r["y"]),tasks={str(k):int((r["task"]==k).sum()) for k in np.unique(r["task"])},
        risk=ra.compare(r,s["base_command"],candidate(s,route)),
        illustrative=ra.compare(r,s["base_command"],candidate(s,(.55,.55,.50,.05))),heads={},task_pairs={},physiology=physiology(r),mirror=mirror_audit(r,s))
    for head in pt.HEADS:
        base_=s[head+"_absolute_shared"];arms={}
        for key,a in s.items():
            if key.startswith(head+"_") and not key.endswith("_mirror"):
                arms[key[len(head)+1:]]=pt.metric(r,base_,a,head)
        for k in ("phase_only","ref_available","ref_gate"):arms[k]=pt.metric(r,base_,s[k],head)
        res["heads"][head]=arms
    res["metadata_only_unstratified"]={}
    for head in pt.HEADS:
        q,y=pt.eligibility(r,head);by={}
        for name in ("phase_only","ref_available","ref_gate"):
            a=s[name];values=[]
            for dom in np.unique(r["domain"][q]):
                for person in np.unique(r["person"][q&(r["domain"]==dom)]):
                    k=q&(r["domain"]==dom)&(r["person"]==person)&np.isfinite(a)
                    if min((k&(y==c)).sum() for c in (0,1))>=6:values.append(float(roc_auc_score(y[k],a[k])))
            by[name]=dict(people=len(values),auc=float(np.mean(values)) if values else None)
        res["metadata_only_unstratified"][head]=by
    res["legacy_hand"]=pt.metric(r,s["legacy_motor"],s["hand_selected"],"hand")
    res["legacy_motor_as_hand_diagnostic"]=pt.metric(r,s["legacy_motor"],s["hand_trajectory_personal"],"hand")
    for task in ("feet","word","subtraction","navigation","left","both_hands","tongue"):
        if (r["task"]==task).any():
            res["task_pairs"]["right_vs_"+task]=pt.metric(r,s["legacy_direction"] if task=="left" else s["legacy_motor"],s["right_selected"],"right",task_pair=("right",task))
    # Held label shuffle diagnostic: preserve record/run compositions; no use for policy selection.
    res["held_permutation"]={}
    for head in pt.HEADS:
        vals=[]
        for seed in (7101,7102,7103,7104,7105):
            pr=pt.permute_trials(r,seed);a=pt.metric(pr,s[head+"_selected"],s[head+"_selected"],head)
            if a["auc"] is not None:vals.append(a["auc"])
        res["held_permutation"][head]=dict(n=len(vals),mean=float(np.mean(vals)) if vals else None,min=float(min(vals)) if vals else None,max=float(max(vals)) if vals else None)
    return res

def public(x):
    if isinstance(x,dict):return {k:public(v) for k,v in x.items() if k not in ("details","selection","sources","excluded")}
    if isinstance(x,list):return [public(v) for v in x]
    return x

def run(out,cache,bnci_root,oldcache,prepare=False,history_only=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    rr,source=fit_rows(cache,bnci_root,prepare);print("FIT",len(rr["y"]),flush=True)
    m=pt.fit(rr);sh={seed:pt.fit(pt.permute_trials(rr,seed),("trajectory",)) for seed in SEEDS}
    old,mold=oldbench.assemble(oldbench.FIT,oldcache,False);st=ra.Study().fit(old)
    ta,ts,tm=cohort(TUNE,st,m,sh,cache,bnci_root,prepare)
    ca,cs,cm=cohort(CHECK,st,m,sh,cache,bnci_root,prepare)
    proposal,grid=choose_route(ta,ts)
    route=proposal["route"] if proposal and ra.compare(ca,cs["base_command"],candidate(cs,proposal["route"]))["pass_risk"] else None
    confirmation=ra.compare(ca,cs["base_command"],candidate(cs,proposal["route"] if proposal else None))
    freeze=dict(sources=source,legacy_sources=mold,fit_windows=len(rr["y"]),fit_tasks={str(k):int((rr["task"]==k).sum()) for k in np.unique(rr["task"])},models={f"{h}:{mode}":v.metadata() for (h,mode),v in m.items()},permuted_models={str(seed):{h:v.metadata() for (h,_),v in models.items()} for seed,models in sh.items()},
                tune=tm,check=cm,grid=grid,proposal=proposal,confirmation=confirmation,selected_route=route)
    lock(out/"freeze.json",freeze);print("FROZEN",route,flush=True)
    if history_only:return
    evaluate_held(out,cache,bnci_root,prepare,st,m,sh,freeze)

def evaluate_held(out,cache,bnci_root,prepare,st,m,sh,freeze):
    route=freeze["selected_route"];proposal=freeze["proposal"];confirmation=freeze["confirmation"]
    results={}
    for d,pp in HELD.items():
        r,s,a=cohort({d:pp},st,m,sh,cache,bnci_root,prepare,True)
        if r is None:results[d]=a;continue
        report=summary(r,s,route);report.update(a);report["excluded_count"]=len(a["excluded"]);report["evaluated_people"]=len(a["selection"])
        lock(out/f"{d}.json",report)
        np.savez_compressed(out/f"{d}-scores.npz",**{k:v for k,v in r.items() if k not in ("current","reference","post")},**s,selected_command=candidate(s,route))
        report["selection_counts"]={head:{choice:sum(v[head]["choice"]==choice for v in a["selection"].values()) for choice in sorted({v[head]["choice"] for v in a["selection"].values()})} for head in pt.HEADS}
        results[d]=public(report);print("HELD",d,len(r["y"]),report["legacy_hand"],flush=True)
    lock(out/"aggregate.json",dict(version="7.0.0",fit_windows=freeze["fit_windows"],fit_tasks=freeze["fit_tasks"],proposal=proposal,confirmation=confirmation,selected_route=route,held=results))
def from_freeze(out,cache,bnci_root,oldcache,prepare=False):
    protocol=json.loads((out/"protocol.json").read_text())
    if protocol!=json.loads(json.dumps(POLICY)):raise ValueError("Protocol mismatch")
    freeze=json.loads((out/"freeze.json").read_text())
    m={}
    for k,v in freeze["models"].items():
        h,mode=k.split(":");m[(h,mode)]=pt.Head.restore(h,mode,v)
    sh={int(seed):{(h,"trajectory"):pt.Head.restore(h,"trajectory",v) for h,v in models.items()} for seed,models in freeze["permuted_models"].items()}
    old,meta=oldbench.assemble(oldbench.FIT,oldcache,False)
    if json.loads(json.dumps(meta))!=freeze["legacy_sources"]:raise ValueError("Legacy source mismatch")
    st=ra.Study().fit(old);print("RESTORED FROZEN",freeze["selected_route"],flush=True)
    evaluate_held(out,cache,bnci_root,prepare,st,m,sh,freeze)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v7.0.0"));p.add_argument("--cache",type=Path,default=data.CACHE);p.add_argument("--bnci-root",type=Path,default=data.BNCI_ROOT);p.add_argument("--old-cache",type=Path,default=Path("data/rhythm_v67/features"));p.add_argument("--prepare",action="store_true");p.add_argument("--history-only",action="store_true");p.add_argument("--held-only",action="store_true");a=p.parse_args();
    if a.history_only and a.held_only:p.error("Choose one stage")
    if a.held_only:from_freeze(a.report,a.cache,a.bnci_root,a.old_cache,a.prepare)
    else:run(a.report,a.cache,a.bnci_root,a.old_cache,a.prepare,a.history_only)
