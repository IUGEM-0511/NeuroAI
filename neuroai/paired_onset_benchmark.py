"""v5.1 same-person baseline and onset-gated recovery. Strict offline audit."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score
from . import paired_onset_data as d, paired_onset as o, effector_rhythm as m
from . import module_synchrony as s,module_synchrony_benchmark as v50,topology_benchmark as b
from . import effector_rhythm_benchmark as v49,delayed_intent as old,delayed_intent_data as dd
from . import synchrony_rest_data as iowa
from .delayed_intent_benchmark import lock
from .effector_benchmark import summarize

NEW_REST=d.NEW_REST
FIX=(.60,.60)
GRID=tuple((mt,dt,h,w) for mt in (.55,.65,.75,.85,.92,.98) for dt in (.60,.70,.80,.90,.98) for h in (0,1,2) for w in (.60,.75,.90))
POLICY=dict(version="5.1.0",release=False,dev=d.DEV,test=d.TEST,
    data="EEGMMIDB original native EDF (NEMAR on004362/v1.0.0); previously assessed people, new within-person paired protocol, not new MI participants. Iowa on004584/v1.0.0 controls 111–125 entirely separate from v5.0 Iowa 101–110.",
    split="Runs 1/2 documented first 60s EO/EC: [0,20) baseline, [20,30) fit, [30,40) map, [40,45) risk, [45,60) test. Full windows only; no overlap across boundaries. Runs 4/6 fit, runs 8/10 first half complete annotation groups map, second half risk (transition frame excluded from split), runs 12/14 test. All on same recording date. No future sample in a prediction.",
    reference="Both rest states require >=30 good 1s windows and >=50% good; new baseline median log Mu/Beta with MAD floor .25; conventional MI-only average using prior quality requirement. Joint model learns MI and same-person true rest; no rest test windows used in fit.",
    witness="Independent logistic model, fit on six development persons, per person/class balanced and trial subsampled: conservative Mu/Beta suppression versus each rest state, central/flank contrast, left-right/midline contrast and change vs 1s earlier. Requires all intervening good contiguous ticks; no label, cue/time-since-cue or classifier score as input. Training label is cue-conditioned, not measured spontaneous volition onset.",
    calibration="Separate motion, direction, witness maps from development held data, local shrinkage maps from each person's independent historical calibration partitions; on single date min_dates=1, no longitudinal stability claim. Iowa has no target labeled motor training: separate shared-only mapping learned on EEGMMIDB history, transferred diagnostics only, mandatory abstention for uncalibrated device policy.",
    timing="2 consecutive witness confirmations before asynchronous addition; synchronous outputs preserved. All-command gate diagnostic only. No bridging bad or missing ticks. Full continuous stream including early and unknown annotation windows; unknown treated as separate non-target in risk audit.",
    selection="Frozen paired thresholds against both historical power/topology control settings (same parent weights retrained to this paired protocol) and class/person absolute budgets; strictly more clean correct trials than both and no lower left/right correct. Search development and individual risk holds only; abstain if none. Fixed thresholds diagnostic, not risk-cleared.",
    grid=GRID,baseline=v49.BASE,topology=v49.TOPOLOGY,risks=old.RISK,
    iowa="First 30s rest reference, next 90s tested, same physical montage. No target labeled motor data, no claims about true intent or safety.")

def split_history(r):
    # Use separated contiguous first and second halves of complete event groups.
    t=r["trial"];valid=t>=0;groups=np.unique(t[valid]);cut=groups[len(groups)//2]
    # Drop one second around boundary so feature windows do not overlap.
    first=np.flatnonzero(t==cut)[0];bound=r["tick"][first]
    return m.subset(r,r["tick"]<=bound-4),m.subset(r,r["tick"]>=bound+4)

def rest_trials(r,seconds=5):
    return dict(r,trial=(r["tick"]//int(seconds/o.HOP)).astype(int))

def person_data(p,man):
    rr={k:d.load(p,k,man) for k in d.RUNS}
    ref=[o.interval(rr[k],0,20) for k in (1,2)]
    rf=[rest_trials(o.interval(rr[k],20,30)) for k in (1,2)]
    rc=[rest_trials(o.interval(rr[k],30,40)) for k in (1,2)]
    rv=[rest_trials(o.interval(rr[k],40,45)) for k in (1,2)]
    rt=[rest_trials(o.interval(rr[k],45,60)) for k in (1,2)]
    fit=[rr[k] for k in (4,6)]
    hold=[split_history(rr[k]) for k in (8,10)]
    return dict(person=rr[1]["person"],base=o.baseline(ref),refcounts=[int(r["ok"].sum()) for r in ref],
        train=fit,train_joint=fit+rf,cal=[a for a,_ in hold]+rc,risk=[z for _,z in hold]+rv,test=[rr[k] for k in (12,14)]+rt)

def local_model(rows,ref,mode):
    if ref is None:return None
    # Never treat unannotated tail as training negative.
    rr=[m.subset(r,r["y"]>=0) for r in rows]
    try:return m.HeadModel(rr,{rr[0]["person"]:ref},mode)
    except ValueError:return None

def setup(person):
    basic=m.ref(person["train"]);joint=person["base"]
    jointref=None if joint is None else joint["power"]
    person.update(basic_ref=basic,joint_ref=jointref,
        local_power=local_model(person["train"],basic,"power"),local_top=local_model(person["train"],basic,"topology"),
        local_joint=local_model(person["train_joint"],jointref,"topology"))
    return person

def score(r,shared,local,ref,witness,base,shared_only=False):
    n=len(r["ok"]);q=r["ok"];z={h:np.full(n,np.nan) for h in s.HEADS}
    if ref is not None and q.any() and shared is not None and (shared_only or local is not None):
        heads=shared.score(r["power"][q],ref)
        if not shared_only:heads=m.combine(heads,local.score(r["power"][q],ref))
        for h,a in heads.items():z[h][q]=a
    out={k:r[k] for k in ("person","domain","date","run","ok","y","phase","trial","tick")}
    out=b.decision(dict(out,**z))
    return dict(out,witness=witness.score(r,base))

def raw(people,stage,shared,witness,shared_only=False):
    out={k:[] for k in ("power","topology","joint")}
    for p in people:
        for r in p[stage]:
            for name,mode,local,ref in (("power","power","local_power","basic_ref"),("topology","topology","local_top","basic_ref"),("joint","topology","local_joint","joint_ref")):
                out[name].append(score(r,shared[mode],p.get(local),p[ref],witness,p["base"],shared_only))
    return out

def maps(rows,prior=None):
    prior=prior or dict(motion=s.IDENTITY,direction=s.IDENTITY,witness=s.IDENTITY)
    # Exclude unlabeled annotation windows when fitting a confidence map.
    rr=[m.subset(r,r["y"]>=0) for r in rows]
    z,f=s.calibrate(rr,prior,min_dates=1)
    z["witness"],f["witness"]=s.params(s.trial_scores(rr,"witness",(0,1,2,3),(1,2)),prior["witness"],min_dates=1)
    return z,f

def calibrated(rows,by):
    return [o.apply_witness_map(s.apply(r,by[r["person"]]),by[r["person"]]["witness"]) for r in rows]

def fixed(rows,prior=None,cfg=(*FIX,0)):
    return s.commands(rows if prior is None else [s.apply(r,prior) for r in rows],cfg)

def commands(rows,config,all_commands=False):
    return [o.gated(r,config[:3] if config is not None else None,config[3] if config is not None else 1.01,all_commands) for r in rows]

def controls(x):return fixed(x["power"],cfg=(*v49.BASE,0)),fixed(x["topology"],cfg=(*v49.TOPOLOGY,0))

def select(x):
    rows=x["joint"];a=v49.Audit(rows);base,top=controls(x)
    refs=[(a.metric(c),a.risks(c),a.dayrisk(c)) for c in (base,top)]
    counts=[old.totals(r[0]) for r in refs];best=None
    for cfg in GRID:
        z=commands(rows,cfg);tot=old.totals(a.metric(z))
        if any(tot["correct"]<=t["correct"] or tot["left_correct"]<t["left_correct"] or tot["right_correct"]<t["right_correct"] for t in counts):continue
        if not all(a.strict(z,*ref) for ref in refs):continue
        rank=(tot["correct"],tot["left_correct"],tot["right_correct"],-tot["wrong"],-tot["false_episodes"],-cfg[2],cfg[3],cfg[0],cfg[1])
        if best is None or rank>best[0]:best=rank,cfg,tot
    return None if best is None else dict(config=best[1],hold_counts=best[2])

def config(x):return None if x is None else x["config"]
def subset(x,p):return {k:[r for r in v if r["person"]==p] for k,v in x.items()}

def rest_counts(rows,cmd):
    by=[]
    for r,z in zip(rows,cmd,strict=True):
        adj=np.r_[False,np.diff(r["tick"])==1]
        starts=(z>0)&(~adj|np.r_[True,z[1:]!=z[:-1]])
        by.append(dict(person=r["person"],run=r["run"],frames=len(z),eligible=int((r["ok"]&np.isfinite(r["motion"])&np.isfinite(r["direction"])).sum()),witness_eligible=int(np.isfinite(r["witness"]).sum()),
            episodes=int(starts.sum()),left=int((starts&(z==1)).sum()),right=int((starts&(z==2)).sum()),active=int((z>0).sum())))
    frames=sum(r["frames"] for r in by);ep=sum(r["episodes"] for r in by);eligible=sum(r["eligible"] for r in by)
    pp=set(r["person"] for r in by);hits=len({r["person"] for r in by if r["episodes"]})
    return dict(people=len(pp),frames=frames,eligible=eligible,witness_eligible=sum(r["witness_eligible"] for r in by),episodes=ep,active=sum(r["active"] for r in by),
        exposure_minutes=frames*.25/60,episodes_per_hour=ep/(frames*.25/3600) if frames else None,eligible_episodes_per_hour=ep/(eligible*.25/3600) if eligible else None,
        people_with_false=hits,upper95_people_any_false=float(beta.ppf(.95,hits+1,len(pp)-hits)) if hits<len(pp) else 1.,individual=by)

def test_report(x,original,newmaps,gpolicy,policies,oldprior):
    rows=x["joint"];base,top=controls(x)
    prior=[s.apply(r,oldprior) for r in x["topology"]]
    joint=original["joint"]
    pred=dict(matched_power=base,prior_topology=top,
        v50_fixed_synchronous=fixed(prior),v50_fixed_sync=fixed(prior,cfg=(*FIX,2)),
        joint_uncalibrated=fixed(joint),joint_calibrated=fixed(rows),joint_calibrated_sync=fixed(rows,cfg=(*FIX,2)),
        fixed_onset_gated=commands(rows,(*FIX,2,.60)),fixed_gate_all=commands(rows,(*FIX,2,.60),True),
        global_policy=commands(rows,config(gpolicy)),
        individual_policy=[commands([r],config(policies[r["person"]]))[0] for r in rows])
    audit=v49.Audit(rows);tm=audit.metric(top);tp=audit.risks(top);td=audit.dayrisk(top);bt=old.totals(tm)
    out={}
    for k,z in pred.items():
        q=summarize(rows,z,base);tot=q["totals"];q["topology_pass"]=audit.strict(z,tm,tp,td)
        q["safe_gain_both"]=bool(q["observed_safe_gain"] and q["topology_pass"] and tot["correct"]>bt["correct"] and tot["left_correct"]>=bt["left_correct"] and tot["right_correct"]>=bt["right_correct"])
        ix=[i for i,r in enumerate(rows) if r["run"] in (1,2)]
        # Eligibility must correspond to the actual classifier used by each arm.
        actual=x["power"] if k=="matched_power" else x["topology"] if k.startswith(("prior","v50")) else rows
        q["real_rest"]=rest_counts([actual[i] for i in ix],[z[i] for i in ix])
        print("PAIRED",k,tot,"rest episodes",q["real_rest"]["episodes"],"safe",q["safe_gain_both"],flush=True)
        out[k]=q
    witness_info={}
    for r in rows:
        p=r["person"];witness_info.setdefault(p,[]).extend(s.trial_scores([r],"witness",(0,1,2,3),(1,2)))
    auc={p:float(roc_auc_score([v[2] for v in a],[v[3] for v in a])) for p,a in witness_info.items() if len({v[2] for v in a})==2}
    timing={k:v50.timing_pair(rows,pred["joint_calibrated"],pred[k]) for k in ("joint_calibrated_sync","fixed_onset_gated","fixed_gate_all")}
    return dict(methods=out,witness_auc=auc,timing=timing,people=len({r["person"] for r in rows}),
        windows=sum(len(r["ok"]) for r in rows),quality_good=sum(int(r["ok"].sum()) for r in rows),
        motion_eligible=sum(int(np.isfinite(r["motion"]).sum()) for r in rows),witness_eligible=sum(int(np.isfinite(r["witness"]).sum()) for r in rows),
        trials={str(c):sum(len(np.unique(r["trial"][r["y"]==c])) for r in rows) for c in sorted({int(c) for r in rows for c in np.unique(r["y"])})})

def transfer_report(shared,witness,prior,oldprior):
    man=iowa.manifest();rdata=[iowa.load(p,man) for p in NEW_REST];new=[];oldrows=[]
    for r in rdata:
        ref=o.interval(r,0,30);test=o.interval(r,30,120);base=o.baseline([ref]);rr=m.ref([ref])
        oldrows.append(score(test,shared["topology"],None,rr,witness,base,True))
        new.append(score(test,shared["topology"],None,None if base is None else base["power"],witness,base,True))
    cal=[o.apply_witness_map(s.apply(r,prior),prior["witness"]) for r in new]
    oldcal=[s.apply(r,oldprior) for r in oldrows]
    arms={"v50_fixed_sync":(oldcal,fixed(oldcal,cfg=(*FIX,2))),
        "new_fixed_sync":(cal,fixed(cal,cfg=(*FIX,2))),"new_fixed_onset_gated":(cal,commands(cal,(*FIX,2,.60))),
        "new_fixed_gate_all":(cal,commands(cal,(*FIX,2,.60),True)),
        "uncalibrated_device_abstain":(cal,commands(cal,None))}
    out={k:rest_counts(r,z) for k,(r,z) in arms.items()}
    for k,v in out.items():print("IOWA",k,{x:v[x] for x in ("frames","eligible","witness_eligible","episodes","exposure_minutes","episodes_per_hour")},flush=True)
    return out

def run(report,oldparam):
    report.mkdir(parents=True,exist_ok=True);lock(report/"frozen_protocol.json",POLICY)
    parent=json.loads(oldparam.read_text());oldprior=parent["dev"]["global_prior"]
    shared,_=v50.models()
    man=d.manifest();dev=[setup(person_data(p,man)) for p in d.DEV]
    bases={p["person"]:p["base"] for p in dev}
    witness=o.Witness([r for p in dev for r in p["train_joint"]],bases)
    devcal=raw(dev,"cal",shared,witness);globalmap,mapflags=maps(devcal["joint"])
    sharedcal=raw(dev,"cal",shared,witness,True);sharedmap,sharedflags=maps(sharedcal["joint"])
    print("DEV MAPS",globalmap,mapflags,"SHARED",sharedmap,sharedflags,flush=True)
    devrisk=raw(dev,"risk",shared,witness);devrisk["joint"]=calibrated(devrisk["joint"],{p["person"]:globalmap for p in dev})
    gp=select(devrisk);print("DEV POLICY",gp,flush=True)
    pp=[setup(person_data(p,man)) for p in d.TEST]
    hold=raw(pp,"cal",shared,witness);pm={};flags={}
    for p in pp:
        person=p["person"];pm[person],flags[person]=maps(subset(hold,person)["joint"],globalmap)
    risk=raw(pp,"risk",shared,witness);risk["joint"]=calibrated(risk["joint"],pm)
    policies={p["person"]:select(subset(risk,p["person"])) for p in pp}
    detail={p["person"]:dict(rest_good=p["refcounts"],rest_reference=p["base"] is not None,prior_reference=p["basic_ref"] is not None,joint_model=p["local_joint"] is not None,prior_model=p["local_top"] is not None) for p in dev+pp}
    frozen=dict(oldprior=oldprior,global_map=globalmap,global_flags=mapflags,shared_map=sharedmap,shared_flags=sharedflags,person_maps=pm,person_flags=flags,global_policy=gp,person_policies=policies,reference_status=detail)
    lock(report/"frozen_parameters.json",frozen)
    print("FROZEN",detail,flush=True)
    origin=raw(pp,"test",shared,witness);x=dict(origin,joint=calibrated(origin["joint"],pm))
    result=test_report(x,origin,pm,gp,policies,oldprior)
    lock(report/"paired_metrics.json",result)
    rest=transfer_report(shared,witness,sharedmap,parent["shared_only_prior"])
    lock(report/"metrics.json",dict(policy=POLICY,frozen=frozen,paired=result,iowa=rest,release=False))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--report",type=Path,default=Path("reports/v5.1.0"));a.add_argument("--parent",type=Path,default=Path("reports/v5.0.0/frozen_parameters.json"));z=a.parse_args();run(z.report,z.parent)
