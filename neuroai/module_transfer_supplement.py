"""Post-primary, separately frozen independent witness confidence experiment.

Primary held cohorts were observed before this protocol; they are NOT used in
the threshold selection or reused as supplementary held evidence.
"""
import argparse,itertools
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from . import module_transfer as mt, module_transfer_benchmark as bench, cognitive_evidence as ce
from .delayed_intent_benchmark import lock

PEOPLE=(90,91,92,93)
# Source-clock exclusion before scoring: raw/BIDS rate is 128 Hz and the
# event table sample values contradict onset at that sampling rate.
EXCLUDED={92:"128 Hz source; BIDS onset/sample mismatch at physical sampling rate"}
GRID=tuple(itertools.product(mt.BUDGETS,(.50,.55,.60,.65),(.52,.55,.60,.65),(.50,.55,.60)))
POLICY=dict(version="6.6.0-supplement",release=False,primary_held_observed=True,held=PEOPLE,
    historical_tune=103,historical_check=104,fit=bench.FIT,cal=bench.CAL_RUNS,test=bench.TEST_RUNS,
    rationale="Primary product-of-weak-witness scores limited command coverage. Separate confidence limits do not treat heads as independent calibrated probabilities. New supplementary participants excluded from primary, fitting, tune and check.",
    grid=GRID,route="Rescue-only, preserve baseline, all three witnesses must be available (trained alternatives permitted). Require no new false/wrong windows, no lost correct, no new erroneous trials, no lost correct trials and strict window gain in tune and same policy in check. No held selection.")

def witness(scores,m,d,c):
    a=np.where(np.isfinite(scores["motor"]),scores["motor"],scores["pair"])
    b=scores["direction"]
    z=np.where(np.isfinite(scores["cognitive"]),scores["cognitive"],scores["lite"])
    ok=np.isfinite(a)&np.isfinite(b)&np.isfinite(z)&(a>=m)&(np.maximum(b,1-b)>=d)&(z>=c)
    return np.where(ok,np.where(b>=.5,2,1),0)

def get_scores(flat,budget):return {k:flat[f"score_{budget}_{k}"] for k in mt.GROUPS}

def propose(r,base,s):
    out=[]
    y=r["y"]
    for n,m,d,c in GRID:
        p=mt.rescue(base,witness(get_scores(s,n),m,d,c))
        new=int(((p>0)&(p!=y)&(p!=base)).sum())
        gain=int(((p==y)&(y>0)&(base!=y)).sum())
        # Trial audit needed only when window-level criteria pass.
        passed=False
        if new==0 and gain>0:passed=mt.compare(r,base,p)["pass_risk"]
        out.append(dict(params=[n,m,d,c],new_errors=new,gained_correct=gain,pass_risk=bool(passed)))
    allow=[a for a in out if a["pass_risk"]]
    a=max(allow,key=lambda a:(a["gained_correct"],sum(a["params"][1:]),-a["params"][0])) if allow else None
    return a,out

def command(flat,base,proposal):
    if proposal is None:return base.copy()
    n,m,d,c=proposal["params"]
    return mt.rescue(base,witness(get_scores(flat,n),m,d,c))

def auc(y,s):
    q=np.isfinite(s);a=np.asarray(y)[q];v=np.asarray(s)[q];n=int(a.sum());k=len(a)-n
    return float((rankdata(v)[a].sum()-n*(n+1)/2)/(n*k)) if n and k else None

def diagnostic(r,flat):
    """Conditional direction discrimination, coverage and score bottlenecks.
    These are NOT command accuracy or certified confidence."""
    y=r["y"];s0=get_scores(flat,0);d={}
    for n in mt.BUDGETS:
        s=get_scores(flat,n);q=(y>0)&np.isfinite(s["direction"]);pred=np.where(s["direction"]>=.5,2,1)
        d[str(n)]=dict(direction_correct=[int((q&(y==k)&(pred==k)).sum()) for k in (1,2)],
            direction_n=[int((q&(y==k)).sum()) for k in (1,2)],
            direction_auc=auc(y[q]==2,s["direction"][q]))
    a=np.where(np.isfinite(s0["motor"]),s0["motor"],s0["pair"]);b=s0["direction"]
    c=np.where(np.isfinite(s0["cognitive"]),s0["cognitive"],s0["lite"])
    q=(y>0)&np.isfinite(a)&np.isfinite(b)&np.isfinite(c)
    prod=a*np.maximum(b,1-b)
    return dict(direction=d,motion_auc=auc(y>0,a),cognitive_auc=auc(y>0,c),complete_hand=int(q.sum()),
        hand_motion_ge_50=int((q&(a>=.5)).sum()),hand_cog_ge_50=int((q&(c>=.5)).sum()),
        hand_product_ge_60=int((q&(prod>=.6)).sum()),
        hand_product_max=float(np.max(prod[q])) if q.any() else None,
        hand_product_median=float(np.median(prod[q])) if q.any() else None)

def run(out,cache,prepare):
    out.mkdir(parents=True,exist_ok=True);lock(out/"supplement-protocol.json",POLICY)
    f,_=bench.assemble(bench.FIT,cache,prepare);st=mt.Study().fit(f)
    history=[]
    for plan,p in ((bench.TUNE,103),(bench.CHECK,104)):
        r,_=bench.assemble(plan,cache,prepare);a,b,_=bench.get_external(p,cache,prepare)
        history.append(bench.evaluate(st,[(r,None),(a,b)]))
    tr,tp,_,_,ts=history[0];cr,cp,_,_,cs=history[1]
    proposal,grid=propose(tr,tp["strict"],ts)
    chk=mt.compare(cr,cp["strict"],command(cs,cp["strict"],proposal))
    selected=proposal if proposal and chk["pass_risk"] else None
    lock(out/"supplement-freeze.json",dict(proposed=proposal,tune_grid=grid,check=chk,selected=selected))
    print("SUPPLEMENT FROZEN",selected,"proposal",proposal,flush=True)
    groups=[];sources={}
    for p in PEOPLE:
        if p in EXCLUDED:continue
        a,b,m=bench.get_external(p,cache,prepare);groups.append((a,b));sources.update(m)
    r,ps,au,q,flat=bench.evaluate(st,groups);base=ps["strict"]
    ps["selected"]=command(flat,base,selected)
    # Fixed illustrative independent witness rule, not a candidate selected
    # using the new held observations.
    for n in mt.BUDGETS:ps[f"witness_{n}"]=witness(get_scores(flat,n),.55,.55,.50)
    outd=dict(sources=sources,excluded={str(k):v for k,v in EXCLUDED.items()},quality=mt.quality(r),calibration=au,diagnostic=diagnostic(r,flat),
        comparisons=bench.comparisons(r,ps),per_person={})
    for p in PEOPLE:
        if p in EXCLUDED:continue
        q=r["person"]==p;outd["per_person"][str(p)]=diagnostic(ce.subset(r,q),{k:v[q] for k,v in flat.items()})
    lock(out/"supplement.json",outd);np.savez_compressed(out/"supplement-checkpoint.npz",**r,**flat,**{f"cmd_{k}":v for k,v in ps.items()})
    print("SUPPLEMENT HELD",outd["quality"],outd["diagnostic"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.6.0"));p.add_argument("--cache",type=Path,default=Path("data/module_v66/features"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.cache,a.prepare)
