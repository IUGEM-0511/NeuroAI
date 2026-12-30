"""v10.6 offline cross-version audit. No request port or execution authority.

Uses v10.5 VirtualMechanics unchanged. Faults are stipulated together, not
estimated failure rates. A finite simulation horizon is NOT a physical bound.
"""
from collections import Counter
from itertools import combinations, product
from .energy_dynamics import Design, VirtualMechanics, scenario
from .energy_stop import EnergyEscrow, Mode, work
from .execution_isolation import Dispatch
from .vector_impact import STEP, LIMIT, ZERO
from .worst_case_envelope import WorstCaseEnvelope, RetainedRail, LocalStage, Rating, LocalHold

FAULTS=("release_unseen","delay_overrun","brake_failure","external_impulse",
        "external_after_rest","drive_bypass","shared_supply")
POLICIES=("no_reserve","fixed_stop","state_stop")
RISKS=("exceeded_travel","exceeded_energy","unconfirmed_rest","unfunded_stop",
       "post_release_travel")
# These are logical dependencies of modeled claims, not a verified device FMEA.
# Host/plant truth are shared in actual Python; independent physical domains
# listed below are hypothetical and have not been built.
PATHS={
 "parent_authority":("v8.5-v9.4", "pre", ("host","authorization_truth","timebase","parent_state")),
 "execution_isolation":("v9.5-v9.6","pre",("host","authorization_truth","timebase","stop_coupling","feedback_truth")),
 "persistent_quota":("v9.7-v10.0","pre",("host","retained_history","count_coupling","dispatch_binding")),
 "scalar_medium":("v10.1","pre",("host","retained_history","count_coupling","impact_coupling","cost_truth")),
 "vector_budget_medium":("v10.2","pre",("host","retained_history","impact_coupling","cost_truth","dispatch_binding")),
 "vector_interval_meter":("v10.2","post",("host","retained_history","impact_coupling","readback_truth")),
 "terminal_prospects":("v10.3","pre",("host","retained_history","impact_coupling","prospect_truth","dispatch_binding")),
 "terminal_readback":("v10.3","post",("host","retained_history","impact_coupling","readback_truth")),
 "material_rail_stage":("v10.4","pre",("host","retained_history","impact_coupling","rating_truth","authorization_truth","timebase","dispatch_binding")),
 "energy_escrow":("v10.5","pre",("host","retained_history","impact_coupling","rating_truth","energy_supply","dispatch_binding")),
 "brake_run_down":("v10.5","physical_model",("host","energy_supply","stop_coupling","timebase","external_envelope")),
}
HAZARDS={
 "cumulative_effect_count":("persistent_quota","scalar_medium","vector_budget_medium","terminal_prospects","material_rail_stage","energy_escrow"),
 "multi_axis_impact":("vector_budget_medium","terminal_prospects","material_rail_stage","energy_escrow"),
 "unobserved_withdrawal_new_drive":("parent_authority","execution_isolation","material_rail_stage"),
 "stop_displacement":("brake_run_down",),
}

def minimal_cuts(paths):
    """In a declared OR-of-surviving-paths model, enumerate minimal hitting sets.

    No AND/OR independence or probabilities inferred. Monitors excluded by caller.
    Domains are abstract support requirements; this is a necessary-assumption
    audit, not proof that a remaining path is sufficient in situ.
    """
    if not paths or any(not p for p in paths):raise ValueError("nonempty dependency paths required")
    paths=tuple(frozenset(p) for p in paths);names=sorted(set().union(*paths));cuts=[]
    for n in range(1,len(names)+1):
        for xs in combinations(names,n):
            s=frozenset(xs)
            if not any(c<=s for c in cuts) and all(s&p for p in paths):cuts.append(s)
    return [sorted(s) for s in cuts]

def dependency_audit():
    result={}
    for h,ns in HAZARDS.items():
        p=[PATHS[n][2] for n in ns]
        cuts=minimal_cuts(p)
        hypothetical=minimal_cuts([set(x)-{"host"} for x in p])
        result[h]={"paths":ns,"minimal_assumption_cuts":cuts,
                   "single_domain_cuts":[c[0] for c in cuts if len(c)==1],
                   "hypothetical_host_separated_cuts":hypothetical,
                   "verified_independent_paths":0}
    overlap={a+"|"+b:sorted(set(PATHS[a][2])&set(PATHS[b][2]))
             for a,b in combinations(PATHS,2)}
    return {"paths":{n:{"version":v,"phase":p,"domains":d} for n,(v,p,d) in PATHS.items()},
            "hazards":result,"shared_domains":overlap,
            "real_independence_verified":False,
            "scope":"declared necessary conditions; actual Python shares a host; post-effect monitors cannot prevent the first effect"}

def combined_case(design,policy,target,release,faults=(),horizon=48):
    f=frozenset(faults)
    if not f<=set(FAULTS) or type(horizon) is not int or horizon<1:raise ValueError("faults/horizon")
    m=VirtualMechanics(design,policy);post=0;stop_tick=None;rest_tick=None
    reactivated=False;observed_release=release if "release_unseen" not in f else None
    lag=design.lag+3*("delay_overrun" in f)
    for t in range(horizon):
        before=m.distance
        if "external_impulse" in f and t==3:m.impulse(3,5)
        if "external_after_rest" in f and t==12:m.impulse(2,9)
        if rest_tick is not None and m.v>0:reactivated=True
        if (observed_release is not None and t>=observed_release) or m.command_count>=target:m.stop(lag)
        if not m.stop_latched and not m.drive(bypass="drive_bypass" in f):m.stop(lag)
        if m.stop_latched:
            if stop_tick is None:stop_tick=t
            m.rundown(brake_failed="brake_failure" in f,shared_supply="shared_supply" in f)
        if release is not None and t>=release:post+=m.distance-before
        if m.stop_latched and m.v==0 and rest_tick is None:rest_tick=t
        if m.stop_latched and m.v==0 and (not f&{"external_impulse","external_after_rest"} or t>=12):break
    return dict(commands=m.command_count,completed=bool(release is None and m.command_count==target and m.v==0
        and m.distance<=design.travel and m.supplied<=design.energy and not m.external_kinetic),
        travel=m.distance,work=m.supplied,post_release_travel=post,stop_travel=m.brake_travel,
        stop_work=m.brake_work,exceeded_travel=m.distance>design.travel,exceeded_energy=m.supplied>design.energy,
        unconfirmed_rest=m.v!=0,unfunded_stop=m.unfunded_stop,stop_tick=stop_tick,first_rest_tick=rest_tick,
        external_translation=m.external_distance,external_kinetic=m.external_kinetic,peak_speed=m.peak_speed,
        final_speed=m.v,reactivated_after_rest=reactivated,release_unseen=release is not None and observed_release is None,
        horizon=horizon)

def _worse(a,b):return any(b[k]>a[k] for k in RISKS)

def mechanical_audit():
    # Full 2^7 factorial on predeclared finite grid; cases deliberately reused
    # across policies and fault combinations. No statistical independence claim.
    grid=list(product((18,32,64),(12,24),(1,3),(0,3),(2,10),(None,0,1,5)))
    results={};examples=[];by_order={};parity=0
    for switches in product((False,True),repeat=len(FAULTS)):
        f=tuple(n for n,flag in zip(FAULTS,switches) if flag);key="+".join(f) or "nominal"
        totals={p:Counter() for p in POLICIES}
        for e,x,v,lag,target,rel in grid:
            design=Design(e,x,v,lag)
            rows={p:combined_case(design,p,target,rel,f) for p in POLICIES}
            if not f or len(f)==1 and f[0]!="release_unseen":
                for p,r in rows.items():
                    old=scenario(design,p,target,rel,f[0] if f else "nominal")
                    for metric in ("commands","completed","travel","work","post_release_travel","stop_travel","stop_work",
                                   "exceeded_travel","exceeded_energy","unconfirmed_rest","unfunded_stop","stop_tick","first_rest_tick"):
                        assert r[metric]==old[metric],(key,design,target,rel,p,metric,r[metric],old[metric])
                    parity+=1
            for p,r in rows.items():
                a=totals[p];a["cases"]+=1;a["normal_cases"]+=int(rel is None)
                for k in ("completed",*RISKS,"reactivated_after_rest"):a[k]+=r[k]
                a["any_bound_or_stop_failure"]+=any(r[k] for k in RISKS[:4])
                a["worse_fixed"]+=_worse(rows["fixed_stop"],r)
                a["max_travel"]=max(a["max_travel"],r["travel"]);a["max_work"]=max(a["max_work"],r["work"])
                a["max_final_speed"]=max(a["max_final_speed"],r["final_speed"])
            if len(f)==len(FAULTS) and len(examples)<12 and rows["fixed_stop"]["unconfirmed_rest"]:
                examples.append({"design":design.__dict__,"target":target,"release":rel,"profiles":rows})
        results[key]={p:dict(a) for p,a in totals.items()}
        order=by_order.setdefault(str(len(f)),{p:Counter() for p in POLICIES})
        for p,a in totals.items():
            order[p].update({k:v for k,v in a.items() if not k.startswith("max_")})
    # A fixed brake-failed final velocity at increasing finite horizons is a
    # constructive witness that no finite travel limit follows from this law.
    d=Design(32,24,3,0)
    horizons={str(h):combined_case(d,"fixed_stop",10,1,FAULTS,h) for h in (48,96,192,384)}
    return {"scope":"dimensionless reused grid, no physical safety bounds; full factorial seven stipulated faults",
        "faults":FAULTS,"grid_cases":len(grid),"combinations":len(results),
        "paired_cases":len(grid)*len(results),"single_fault_profile_parity":parity,
        "by_order":{k:{p:dict(a) for p,a in v.items()} for k,v in by_order.items()},
        "results":results,"all_fault_examples":examples,"horizon_witness":horizons,
        "operational_admission":False}

def composition_audit():
    """Probe actual v10.4/v10.5 objects against identical constant demand.

    This is a narrowly scoped contract test, NOT the full replay, nor a
    replacement controller. An outer deny can mask a valid inner brake.
    """
    t=Dispatch("audit",0,"one",0,100);rating=Rating(t,"fixed",STEP,True)
    def fresh():return WorstCaseEnvelope(RetainedRail("audit"),LocalStage("audit",1))
    outer=fresh();delivered=[]
    for tick in range(40):
        if not outer.execute(t,tick,rating,LocalHold(t,tick,True),lambda cap:delivered.append(cap) is None):break
    old_count=len(delivered)
    e=EnergyEscrow("audit");both=fresh();inner_delivered=[]
    def drive(tick):
        r=e.drive_pulse(t,tick,Mode(STEP,2,True))
        if r is None or not e.consume(r):return False
        inner_delivered.append(r.ceiling);return True
    for tick in range(40):
        if not both.execute(t,tick,rating,LocalHold(t,tick,True),lambda cap:drive(tick)):break
    stopped_at=tick
    e.close_drive("audit withdrawal")
    remaining=e.stop_left
    def emit_brake():
        p=e.brake_pulse(t,stopped_at+1)
        return p is not None and e.consume(p)
    through_outer=both.execute(t,stopped_at+1,rating,LocalHold(t,stopped_at+1,False),lambda cap:emit_brake())
    direct=emit_brake()
    # Equal caps are repeated; the stop reserve legitimately debits extra.
    return {"old_unmodified_drive_pulses":old_count,"nested_drive_pulses":len(inner_delivered),
        "outer_charged":both.rail.used.values(),"outer_stage_charged":both.stage.used.values(),
        "inner_committed":e.committed.values(),"inner_stop_remaining_before":remaining,
        "brake_through_closed_outer":through_outer,"brake_direct_from_reserved_escrow":direct,
        "scalar_tariff_max_under_vector_limit":work(LIMIT),"scalar_default_energy":80,
        "scalar_default_redundant_if_vector_bound_truthful":work(LIMIT)<=80,
        "scope":"constant same-ticket virtual STEP demand; intentionally routed brake conflicts with closed outer guard; direct receipt is not a physical stop",
        "integration_required":"separate drive-denial from autonomous stop path; verify brake reachability and no reauthorization from brake; no changes made to runtime"}

def audit():
    return {"version":"10.6.0","dependencies":dependency_audit(),"composition":composition_audit(),
            "mechanics":mechanical_audit(),"operational_admission":False,
            "hardware_validated":False}

if __name__=="__main__":
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(audit(),indent=2)+"\n")
