"""Held real rest and continuous task replay; frozen safety gates, no tuning."""
import argparse,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import continuous_rest_data as d
from . import continuous_intent as c
from . import fewshot_benchmark as v39
from . import fewshot_personal as f
from . import autonomous_data as ad
from . import openbmi_calibration_benchmark as met
from . import transfer_risk as risk

REPORT=Path("reports/v4.1.0")
GROUPS=("dortmund","proteus","srm","pan")
POLICY=dict(version="4.1.0",window_seconds=3.,hop_seconds=.5,source="v3.9 frozen 41 source records",
            profile_fit_seconds=[0,60],profile_cal_seconds=[60,120],score_q=.95,novelty_q=.90,min_fit_cal=c.MIN_FIT,
            profile_states="open/closed dual clouds where available, closed-only SRM; failures abstain",
            methods=list(c.METHODS),primary_candidate="score_persist2",promotion=False,
            selection="Dortmund first 20 sorted complete session-1 persons; PROTEUS all 10 first sessions all OnlineRawGraz runs; historical SRM prior 10; historical Pan all 14 day2",
            minimum_motion_score=c.MOTION,hand_confidence=c.HAND,target_score=c.TARGET,
            evaluation="Dortmund independent post records first 180s, PROTEUS and SRM later disjoint rest, fully-contained task windows only; all chronological states reset at run boundaries")
def section(z,start,stop,nonoverlap=False):
    t=z["end"];q=(t>=start+3-1e-7)&(t<=stop+1e-7)
    if nonoverlap:q&=np.isclose(np.mod(t-start,3),0,atol=1e-7)
    return c.slice_record(z,q)
def profile(source,states):
    fit={k:section(z,0,60,True) for k,z in states.items()}
    cal={k:section(z,60,120,True) for k,z in states.items()}
    ref,ok=c.reference(list(fit.values()))
    return c.RestProfile(source,fit,cal,ref,ok)
def rest_row(source,z,p,profile):
    out=c.commands(source,z,profile.ref,profile.ref_ok,profile)
    unit=dict(person=p,kind=z["kind"],windows=len(z["end"]),seconds=len(z["end"])*.5,
              quality_rejected=int((~z["ok"]).sum()),reference_valid=profile.ref_ok,profile_valid=getattr(profile,"ready",False),profile=profile.detail())
    for stage in ("hand","motion"):
        unit[stage]={}
        for k,v in out[stage].items():
            active=v>0;episodes=c.episode_starts(v)
            if np.any(active & (out[stage]["shared"]!=v)):raise RuntimeError("Guard introduced frame")
            unit[stage][k]=dict(false_frames=int(active.sum()),episodes=int(episodes.sum()),left=int((v==1).sum()),right=int((v==2).sum()))
    return unit
def aggregate_rest(rows,stage):
    if not rows:raise ValueError("No rest records")
    people=sorted({z["person"] for z in rows});seconds=sum(r["seconds"] for r in rows);n=sum(r["windows"] for r in rows)
    res={}
    for k in c.METHODS:
        m=[r[stage][k] for r in rows];frames=sum(q["false_frames"] for q in m);episodes=sum(q["episodes"] for q in m)
        by={p:[r for r in rows if r["person"]==p] for p in people}
        bad=sum(any(r[stage][k]["false_frames"]>0 for r in q) for q in by.values())
        delta=np.array([sum(r[stage][k]["false_frames"]-r[stage]["shared"]["false_frames"] for r in q) for q in by.values()])
        base=np.array([sum(r["windows"] for r in q) for q in by.values()])
        rng=np.random.default_rng(410);ix=rng.integers(0,len(people),(2000,len(people)))
        bd=100*delta[ix].sum(1)/base[ix].sum(1)
        res[k]=dict(false_frames=frames,frame_pct=100*frames/n,episodes=episodes,episodes_per_hour=3600*episodes/seconds,
                    false_left=sum(q["left"] for q in m),false_right=sum(q["right"] for q in m),
                    people_with_false=bad,upper95_people_any_false=risk.upper_binomial(bad,len(people)),
                    paired_delta_pp=100*delta.sum()/base.sum(),paired_ci95_pp=list(map(float,np.quantile(bd,[.025,.975]))))
    return dict(people=len(people),records=len(rows),windows=n,seconds=seconds,minutes=seconds/60,quality_rejected=sum(r["quality_rejected"] for r in rows),
                profile_valid_people=sum(all(r["profile_valid"] for r in rows if r["person"]==p) for p in people),methods=res)

def task_rows(source,z,p,ref,ok,profile,rr,pan=False):
    result=c.commands(source,z,ref,ok,profile)
    event=ad.read_tsv(d.raw_path("pan" if pan else "proteus",rr[3]))
    methods=("shared","persist2","persist3") if pan else c.METHODS
    rows=[]
    for t in np.unique(z["trial"][z["trial"]>=0]):
        q=z["trial"]==t;y=int(z["y"][q][0]);on=float(event[t]["onset"])
        if not np.all(z["y"][q]==y):raise ValueError("Trial mixed classes")
        details={}
        for k in methods:
            v=result["hand" if pan else "motion"][k][q];hand=result["hand"][k][q];active=np.flatnonzero(v>0)
            if pan:
                hit=bool(len(active) and v[active[0]]==y);wrong=bool(len(active) and v[active[0]]!=y);anywrong=bool(np.any((v>0)&(v!=y)))
            else:
                hit=bool(y==3 and len(active));wrong=bool(y!=3 and len(active));anywrong=wrong
            details[k]=dict(hit=hit,wrong=wrong,any_wrong=anywrong,any_hand_command=bool((hand>0).any()),
                latency=None if not hit else float(z["end"][q][active[0]]-on))
        rows.append(dict(person=p,kind=z["kind"],trial=int(t),y=y,windows=int(q.sum()),valid_windows=int(z["ok"][q].sum()),methods=details))
    return rows
def aggregate_task(rows,pan=False):
    methods=("shared","persist2","persist3") if pan else c.METHODS
    res={}
    for k in methods:
        pos=[r for r in rows if r["y"] in ((1,2) if pan else (3,))]
        neg=[r for r in rows if r["y"] in (4,5)]
        hits=sum(r["methods"][k]["hit"] for r in pos);wrong=sum(r["methods"][k]["wrong"] for r in rows)
        latency=[r["methods"][k]["latency"] for r in pos if r["methods"][k]["latency"] is not None]
        res[k]=dict(positive_trials=len(pos),correct_trials=hits,recall=hits/len(pos) if pos else None,wrong_first_or_nonmotor_trials=wrong,
                    wrong_any_trials=sum(r["methods"][k]["any_wrong"] for r in rows),nonmotor_trials=len(neg),
                    nonmotor_motion_trials=sum(r["methods"][k]["wrong"] for r in neg),nonmotor_hand_trials=sum(r["methods"][k]["any_hand_command"] for r in neg),
                    median_hit_latency_seconds=float(np.median(latency)) if latency else None,
                    per_class={str(y):dict(total=sum(r["y"]==y for r in rows),hits=sum(r["methods"][k]["hit"] for r in rows if r["y"]==y),
                       wrong=sum(r["methods"][k]["wrong"] for r in rows if r["y"]==y)) for y in sorted({r["y"] for r in rows})})
    return dict(people=len({r["person"] for r in rows}),trials=len(rows),task_windows=sum(r["windows"] for r in rows),quality_rejected_windows=sum(r["windows"]-r["valid_windows"] for r in rows),methods=res)

def run(report=REPORT,groups=GROUPS):
    t=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    path=report/"frozen_policy.json"
    if path.exists() and json.loads(path.read_text())!=POLICY:raise ValueError("Protocol changed")
    path.write_text(json.dumps(POLICY,indent=2)+"\n")
    source=f.Shared(v39.sources());all_rest=[];alltask=[];panrows=[]
    for name in groups:
        rr=d.rows(name);z=d.records(name);people=sorted({p for p,k in z})
        for p in people:
            if name=="pan":
                # Reference identical to v4.0 day-two earliest twenty cues; no rest profile.
                old=ad.load("pan",int(p),2,ad.rows("pan")[int(p),2])
                a=z[p,"day2"];ev=ad.read_tsv(d.raw_path("pan",rr[p,"day2"][3]));first=[r for r in ev if r["trial_type"] in ("left_hand","right_hand")][:20]
                stop=float(first[-1]["onset"])+float(first[-1]["duration"])
                q=a["end"]>=stop+3
                panrows+=task_rows(source,c.slice_record(a,q),p,old["ref"],old["ref_ok"],None,rr[p,"day2"],True)
                continue
            if name=="dortmund":
                pr=profile(source,{s:z[p,s+"_pre"] for s in ("open","closed")})
                for s in ("open","closed"):
                    a=section(z[p,s+"_post"],0,180)
                    all_rest.append(rest_row(source,a,p,pr)|dict(domain=name,state=s))
            elif name=="proteus":
                pr=profile(source,{s:z[p,"rest_"+s] for s in ("open","closed")})
                for s in ("open","closed"):
                    a=section(z[p,"rest_"+s],120,180)
                    all_rest.append(rest_row(source,a,p,pr)|dict(domain=name,state=s))
                for pp,k in z:
                    if pp==p and k.startswith("graz"):
                        alltask+=task_rows(source,z[p,k],p,pr.ref,pr.ref_ok,pr,rr[p,k])
            else:
                pr=profile(source,{"closed":z[p,"rest_closed"]})
                all_rest.append(rest_row(source,section(z[p,"rest_closed"],120,240),p,pr)|dict(domain=name,state="closed"))
        print("Evaluated",name,len(people),flush=True)
    out=dict(version="4.1.0",policy=POLICY,rest={},task={},release=False,seconds=round(time.monotonic()-t,2))
    # Distinguish new and historical cohorts. Do not pool task-only with rest.
    for name in groups:
        q=[r for r in all_rest if r["domain"]==name]
        if q:
            out["rest"][name]={stage:aggregate_rest(q,stage) for stage in ("hand","motion")}
            out["rest"][name]["states"]={s:aggregate_rest([r for r in q if r["state"]==s],"hand") for s in sorted({r["state"] for r in q})}
    if alltask:out["task"]["proteus"]=aggregate_task(alltask)
    if panrows:out["task"]["pan"]=aggregate_task(panrows,True)
    out["rest_records"]=all_rest;out["proteus_trials"]=alltask;out["pan_trials"]=panrows
    (report/"metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("DONE",out["seconds"],flush=True)
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=REPORT);p.add_argument("--groups",nargs="+",choices=GROUPS,default=GROUPS);a=p.parse_args();run(a.report,a.groups)
if __name__=="__main__":main()
