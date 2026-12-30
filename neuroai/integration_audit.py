"""Paired contract-level integration audit. No current/hardware admission.

Historical full-system traces stay in the unchanged v10.6 replay. This audit
compares an intentionally outer-routed legacy brake against the new modeled
stop-only reserve route, on identical initial fixed STEP drive counts. It does
not establish a physical stop or compare whole prior-version policies.
"""
from collections import Counter
from itertools import product
from .integrated_research import IntegratedResearchSession,SimulationConditions,ExecutionState
from .continuous_authorization import Witness
from .revision_guard import RevisionEvidence
from .research_architecture import catalog,synthetic_evidence
from .energy_stop import EnergyEscrow,Mode
from .execution_isolation import Dispatch
from .vector_impact import STEP,LIMIT,ZERO
from .worst_case_envelope import WorstCaseEnvelope,RetainedRail,LocalStage,Rating,LocalHold

TRIGGERS=("cancel","stop","negative_witness","signal_invalid","revision_uncertain",
          "missing_witness","changed_direction","expired_authority","drive_declined")
CONDITIONS={"nominal":SimulationConditions(),"failed_brake":SimulationConditions(False,True),
            "missing_rest_feedback":SimulationConditions(True,False),
            "both_faults":SimulationConditions(False,False)}

def _step(s,t,command,*,seq=None,token=None,drive=False,**kw):
    data=dict(evidence=synthetic_evidence(t,command),revision=RevisionEvidence.CLEAR,
        witness=None if seq is None else Witness(token,seq,t,True),request_drive=drive)
    data.update(kw)
    return s.frame(t,**data)

def prepare(s,n,direction):
    r=_step(s,0,direction);token=r.proposal_token
    assert token and not r.drive_pulse
    r=_step(s,50,direction,seq=0,token=token,drive=True)
    assert not r.drive_pulse
    for i in range(n):
        t=150+i*50
        r=_step(s,t,direction,seq=i+1,token=token,drive=True)
        assert r.drive_pulse and not r.brake_pulse
    return r,token

def legacy_closed_outer_probe(n):
    t=Dispatch("legacy_contract",0,"one",0,100);rating=Rating(t,"fixed",STEP,True)
    outer=WorstCaseEnvelope(RetainedRail(t.session),LocalStage(t.session,1))
    energy=EnergyEscrow(t.session);count=0
    def drive(tick):
        nonlocal count
        p=energy.drive_pulse(t,tick,Mode(STEP,2,True))
        if p is None or not energy.consume(p):return False
        count+=1;return True
    for tick in range(n):
        assert outer.execute(t,tick,rating,LocalHold(t,tick,True),lambda cap:drive(tick))
    outer.close("drive_closed");energy.close_drive("withdrawal")
    def brake(tick):
        p=energy.brake_pulse(t,tick)
        return p is not None and p.role=="brake" and energy.consume(p)
    through=outer.execute(t,n,rating,LocalHold(t,n,False),lambda cap:brake(n))
    return {"drive_pulses":count,"outer_debit":outer.rail.used.values(),"reserved":energy.committed.values(),
            "outer_routed_brake":through,"unused_stop_reserve":energy.stop_left}

def one(trigger,n,direction,condition):
    s=IntegratedResearchSession(research_consent=True,conditions=condition)
    before,token=prepare(s,n,direction)
    legacy=legacy_closed_outer_probe(n)
    # Same drive count and predebit; clocks/token values differ and are not measured.
    assert before.drive_impact.effects==legacy["drive_pulses"] and before.reserved.values()==legacy["reserved"]
    t=150+n*50;seq=n+1
    kw={}
    if trigger=="cancel":kw["cancel"]=True
    elif trigger=="stop":kw["stop"]=True
    elif trigger=="negative_witness":kw["witness"]=Witness(token,seq,t,False)
    elif trigger=="signal_invalid":kw["evidence"]=synthetic_evidence(t,direction,valid=False)
    elif trigger=="revision_uncertain":kw["revision"]=RevisionEvidence.UNCERTAIN
    elif trigger=="missing_witness":kw["witness"]=None
    elif trigger=="changed_direction":kw["evidence"]=synthetic_evidence(t,"right" if direction=="left" else "left")
    elif trigger=="expired_authority":t+=250
    elif trigger=="drive_declined":pass
    else:raise ValueError("trigger")
    r=_step(s,t,direction,seq=seq,token=token,drive=trigger!="drive_declined",**kw)
    trace=[r]
    # Even a later apparently valid positive witness cannot reopen sealed drive.
    for q in range(1,5):
        r=_step(s,t+50*q,direction,seq=seq+q,token=token,drive=True);trace.append(r)
    return {"drive_count":n,"trigger":trigger,"direction":direction,
        "legacy_outer_brake":legacy["outer_routed_brake"],"integrated_brake_reached":any(x.brake_pulse for x in trace),
        "post_seal_drive":sum(x.drive_pulse for x in trace),
        "brake_spent":r.brake_impact.effects,"stop_confirmed_virtual":r.state is ExecutionState.VIRTUAL_REST,
        "unconfirmed_stop":r.state is ExecutionState.STOP_UNCONFIRMED,
        "motion_level_observed":r.virtual_motion_level,
        "reserved":r.reserved.values(),"delivered":r.total_impact.values(),
        "outer_drive_debit":r.outer_drive_debit.values(),
        "limit_violation":not r.total_impact.le(LIMIT),"reservation_violation":not r.total_impact.le(r.reserved),
        "old_drive_equal":before.drive_impact.effects==legacy["drive_pulses"],
        "trigger_reason":trace[0].reason,"final_state":r.state.value,
        "operational_admission":False}

def capacity_probe(condition):
    s=IntegratedResearchSession(research_consent=True,conditions=condition)
    b,token=prepare(s,14,"left")
    r=_step(s,850,"left",seq=15,token=token,drive=True)
    last=_step(s,900,"left",seq=16,token=token,drive=True)
    return {"drive_before":b.drive_impact.effects,"limit_denied":not r.drive_pulse,
            "stop_only_reached":r.brake_pulse,"second_brake":last.brake_pulse,
            "state":last.state.value,"total":last.total_impact.values(),"reserved":last.reserved.values(),
            "outer_drive_debit":last.outer_drive_debit.values(),"both_accounting_valid":last.total_impact.le(last.reserved) and last.reserved.le(LIMIT),
            "operational_admission":False}

def audit():
    summary={};rows=[]
    for name,c in CONDITIONS.items():
        a=Counter()
        for trigger,n,direction in product(TRIGGERS,range(1,15),("left","right")):
            row=one(trigger,n,direction,c);rows.append({"condition":name,**row})
            a["cases"]+=1
            for k in ("legacy_outer_brake","integrated_brake_reached","post_seal_drive","stop_confirmed_virtual",
                      "unconfirmed_stop","limit_violation","reservation_violation","old_drive_equal"):a[k]+=row[k]
        summary[name]=dict(a)
    return {"version":"10.7.0","scope":"predeclared finite synthetic logical contract cases; no new real EEG fit or hardware experiment",
      "catalog":catalog(),"paired_cases":len(rows),"profiles_per_case":2,
      "trigger_types":TRIGGERS,"conditions":list(CONDITIONS),"summary":summary,
      "capacity_probe":{name:capacity_probe(c) for name,c in CONDITIONS.items()},"cases":rows,
      "comparison_scope":"initial drive and retained allocation matched; legacy brake intentionally routed through closed gate; not a replay of all earlier layers",
      "operational_admission":False,"hardware_validated":False}

def verify_history(experiment_dir):
    """Re-run unchanged v10.6 audits and compare whole normalized objects.

    The directory must contain the archived v10.6 experiments/ files. This
    verifies equality against supplied references, not archive authenticity.
    """
    import hashlib,json
    from pathlib import Path
    from .system_boundary_replay import replay
    from .system_boundary_audit import audit as boundary
    root=Path(experiment_dir)
    def compare(name,computed):
        path=root/name;ref=json.loads(path.read_text())
        actual=json.loads(json.dumps(computed))
        if actual!=ref:raise AssertionError("historical regression: "+name)
        return {"matched":True,"archive_file_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    result=replay(json.loads((root/"historical-held-subset.json").read_text()))
    history=compare("replay.json",result)
    mechanics=compare("boundary.json",boundary())
    return {"historical_scope":"entire JSON object equality against v10.6 archived reference",
        "trace_replay":history,"mechanics_and_dependencies":mechanics,
        "profile_metric_matches":result["profile_metric_matches"],"distinct_residual_cases":result["fixed_distinct_residual_cases"],
        "operational_admission":False}

def main():
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--historical-dir",type=Path,help="Optional archived v10.6 experiments directory for full comparison.")
    a=p.parse_args();result=audit()
    if a.historical_dir is not None:result["historical_verification"]=verify_history(a.historical_dir)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
