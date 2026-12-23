"""Post-primary exploratory replay. New held Dortmund people and unseen BH runs."""
import argparse,json
from pathlib import Path
import numpy as np
from . import continuous_rest_data as d
from . import continuous_rest_benchmark as b
from . import continuous_intent as c
from . import continuous_soft as s
from . import fewshot_benchmark as v39
from . import fewshot_personal as f
from . import autonomous_data as ad

POLICY=dict(exploratory=True,design="after primary metrics; no tuning on new follow-up outcomes",soft_motion=s.SOFT_MOTION,soft_hand=s.SOFT_HAND,soft_target=s.SOFT_TARGET,q80=s.Q_RELAXED,
            new_rest="next 10 complete Dortmund session-1 people after primary 20",new_task="all 20 first-session online BrainHero runs of same 10 PROTEUS people, no independent participants",
            methods=list(s.METHODS),reference="earlier rest profile as v4.1; no future fit",release=False)
def prof(source,states):
    p=b.profile(source,states);cal={k:b.section(z,60,120,True) for k,z in states.items()}
    return p,s.threshold80(source,cal,p)
def predict(source,z,ref,refok,p,q80):
    a=c.commands(source,z,ref,refok,p);sc=a["scores"];ok=z["ok"]&refok
    q95=p.score(z,sc)[0] if p is not None else np.zeros(len(ok),bool)
    q80=ok&(sc[:,0]>=q80) if q80 is not None else np.zeros(len(ok),bool)
    out={k:s.compare(v["shared"],sc,ok,q80,q95,k) for k,v in a.items() if k in ("hand","motion")}
    return out
def rest(source,z,p,q80):
    out=predict(source,z,p.ref,p.ref_ok,p,q80)
    return dict(windows=len(z["end"]),quality_rejected=int((~z["ok"]).sum()),profile_valid=getattr(p,"ready",False),
                methods={k:dict(frames=int((v>0).sum()),episodes=int(c.episode_starts(v).sum())) for k,v in out["hand"].items()})
def tasks(source,z,p,q80,ref,refok,rr,pan=False):
    out=predict(source,z,ref,refok,p,q80);v=out["hand" if pan else "motion"];h=out["hand"]
    ev=ad.read_tsv(d.raw_path("pan" if pan else z["domain"],rr[3]));rows=[]
    for t in np.unique(z["trial"][z["trial"]>=0]):
        q=z["trial"]==t;y=int(z["y"][q][0]);a={}
        for k in (("shared","persist2","soft2") if pan else s.METHODS):
            p1=v[k][q];ix=np.flatnonzero(p1>0)
            hit=bool(len(ix) and (p1[ix[0]]==y if pan else y==3))
            wrong=bool(len(ix) and (p1[ix[0]]!=y if pan else y!=3))
            a[k]=dict(hit=hit,wrong=wrong,any_hand=bool((h[k][q]>0).any()),latency=None if not hit else float(z["end"][q][ix[0]]-float(ev[t]["onset"])))
        rows.append(dict(person=z["person"],kind=z["kind"],trial=int(t),y=y,methods=a))
    return rows
def agg_task(rows,pan=False):
    pos=[r for r in rows if r["y"] in ((1,2) if pan else (3,))];neg=[r for r in rows if r["y"] in (4,5)]
    out={}
    for k in (("shared","persist2","soft2") if pan else s.METHODS):
        a=[r["methods"][k] for r in pos];n=[r["methods"][k] for r in neg];la=[r["latency"] for r in a if r["latency"] is not None]
        out[k]=dict(correct=sum(q["hit"] for q in a),positive=len(pos),wrong=sum(r["methods"][k]["wrong"] for r in rows),mental_false=sum(q["wrong"] for q in n),mental=len(n),mental_hand=sum(q["any_hand"] for q in n),median_latency=float(np.median(la)) if la else None)
    return out
def run(report):
    report.mkdir(parents=True,exist_ok=True);lock=report/"frozen_policy.json"
    if lock.exists() and json.loads(lock.read_text())!=POLICY:raise ValueError("Exploratory lock changed")
    lock.write_text(json.dumps(POLICY,indent=2)+"\n")
    source=f.Shared(v39.sources());z=d.records("dortmund_holdout");people=sorted({p for p,k in z});rest_rows=[]
    for p in people:
        pr,q80=prof(source,{k:z[p,k+"_pre"] for k in ("open","closed")})
        for k in ("open","closed"):rest_rows.append(rest(source,b.section(z[p,k+"_post"],0,180),pr,q80)|dict(person=p,state=k))
    n=sum(q["windows"] for q in rest_rows)
    result=dict(policy=POLICY,rest=dict(people=len(people),windows=n,minutes=n*.5/60,profile_valid=sum(all(r["profile_valid"] for r in rest_rows if r["person"]==p) for p in people),
       methods={k:dict(frames=sum(r["methods"][k]["frames"] for r in rest_rows),episodes=sum(r["methods"][k]["episodes"] for r in rest_rows)) for k in s.METHODS},records=rest_rows))
    # Different online interface; earlier baseline from the main study only.
    z=d.records("proteus");bh=d.records("proteus_bh");rr=d.rows("proteus_bh");t=[]
    for p in sorted({p for p,k in bh}):
        pr,q80=prof(source,{k:z[p,"rest_"+k] for k in ("open","closed")})
        for (pp,k),r in bh.items():
            if pp==p:t+=tasks(source,r,pr,q80,pr.ref,pr.ref_ok,rr[p,k])
    result["new_bh"]=dict(trials=len(t),people=len({r["person"] for r in t}),methods=agg_task(t),trial_rows=t)
    pan=d.records("pan");rr=d.rows("pan");t=[]
    for (p,k),r in pan.items():
        old=ad.load("pan",int(p),2,ad.rows("pan")[int(p),2]);ev=ad.read_tsv(d.raw_path("pan",rr[p,k][3]));prefix=[x for x in ev if x["trial_type"] in ("left_hand","right_hand")][19]
        stop=float(prefix["onset"])+float(prefix["duration"])
        t+=tasks(source,c.slice_record(r,r["end"]>=stop+3),None,None,old["ref"],old["ref_ok"],rr[p,k],True)
    result["historical_pan"]=dict(trials=len(t),methods=agg_task(t,True),trial_rows=t)
    (report/"metrics.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print("Rest",result["rest"]["methods"],"BH",result["new_bh"]["methods"],"Pan",result["historical_pan"]["methods"],flush=True)
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=Path("reports/v4.1.0/exploratory"));a=p.parse_args();run(a.report)
if __name__=="__main__":main()
