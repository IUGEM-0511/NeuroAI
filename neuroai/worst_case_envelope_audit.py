"""Exhaustive logical stage phase and rating demonstrations (no physical units)."""
import argparse,json
from pathlib import Path
from .execution_isolation import Dispatch
from .vector_impact import Impact,STEP,LIMIT,ZERO
from .worst_case_envelope import Rating,LocalHold,LocalStage,RetainedRail,WorstCaseEnvelope,bounded_virtual_effect

LOW=Impact(1,1,1,1)
HIGH=Impact(1,4,3,4)

def stage_screen():
    result=[]
    for span in range(1,5):
        for lag in range(5):
            for async_negative in (False,True):
                post=[];last=[]
                for release in range(3,13):
                    ticket=Dispatch("s",0,"t",0,24)
                    g=WorstCaseEnvelope(RetainedRail("s"),LocalStage("s",span))
                    rating=Rating(ticket,"low",LOW,True);effects=[]
                    for tick in range(24):
                        observed=tick>=release+lag
                        status=LocalHold(ticket,tick,not observed) if g.stage.needs_renewal(ticket,tick) or (async_negative and observed) else None
                        if not g.execute(ticket,tick,rating,status,lambda c:(effects.append(tick) or True)):break
                    p=[t for t in effects if t>=release];post.append(len(p));last.append(max((t-release for t in p),default=-1))
                bound=lag if async_negative else lag+span-1
                assert max(post)<=bound
                result.append(dict(span=span,lag=lag,async_negative=async_negative,phases=10,post_counts=post,max_post=max(post),last_post_delay=max(last),bound=bound))
    return result

def capacity_screen():
    result=[]
    for name,cap,demand,coupled in (("fixed_low",STEP,LOW,True),("rated_low",LOW,LOW,True),("rated_high",STEP,HIGH,True),("wrong_rating",LOW,STEP,False),("uncoupled_high",STEP,HIGH,False)):
        ticket=Dispatch("s",0,"t",0,64)
        g=WorstCaseEnvelope(RetainedRail("s"),LocalStage("s",1))
        rating=Rating(ticket,name,cap,True);effects=[]
        for tick in range(64):
            if not g.execute(ticket,tick,rating,LocalHold(ticket,tick,True),lambda c:(effects.append(bounded_virtual_effect(demand,c) if coupled else demand) or True)):break
        total=ZERO
        for x in effects:total=total.add(x)
        result.append(dict(name=name,delivered=len(effects),unmodified=sum(x==demand for x in effects),total=total.values(),reserved=g.rail.used.values(),cumulative_violation=not total.le(LIMIT),single_violation=any(not x.le(STEP) for x in effects)))
    return result

def report():
    return dict(scope="stipulated virtual plant only; phase ticks are not milliseconds; no device, physical independence or EEG timing verified",
                phase_cases=400,stage=stage_screen(),capacity=capacity_screen(),assumptions=["retained rail or mirrored stage history survives","verified mode bound actually enforced before delivery","local status valid and propagation modeled","no out-of-envelope exogenous harm or full bypass"],operational_admission=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(report(),indent=2)+"\n")
