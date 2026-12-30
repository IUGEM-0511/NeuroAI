"""Independent role probes under explicit virtual assumptions."""
import json,argparse
from pathlib import Path
from .vector_impact import *
from .execution_isolation import Dispatch

def ticket(t):return Dispatch("probe",t,str(t),t,t+1)

def isolated():
    costs={"effects_and_effort":Impact(1,1,1,1),"travel":Impact(1,3,1,1),
           "effort":Impact(1,1,2,1),"exposure":Impact(1,1,1,3)}
    out={}
    for name,cost in costs.items():
        for role in ("ledger","medium"):
            part=VectorBudget("probe") if role=="ledger" else VectorMedium("probe")
            count=0
            for t in range(64):
                if role=="ledger":ok=part.consume(part.reserve(ticket(t),t,cost))
                else:ok=part.spend(ticket(t),t,cost)
                if ok:count+=1
            out[name+"_"+role]={"accepted":count,"total":part.used.values(),"sealed":part.sealed,"within":part.used.le(LIMIT)}
    # Trusted cost is a necessary assumption for ledger-only sufficiency.
    b=VectorBudget("probe");truth=ZERO
    for t in range(32):
        if b.consume(b.reserve(ticket(t),t,Impact(1,1,1,1))):truth=truth.add(Impact(1,3,1,3))
    out["ledger_underdeclared"]={"ledger":b.used.values(),"actual":truth.values(),"violation":not truth.le(LIMIT)}
    return out

def calibration(n=100):
    laws=("clean","absolute_noise","bias","drift","swap","missing","forged_common_origin")
    out={}
    for law in laws:
        for interval in (False,True):
            accepted=detected=violations=step_errors=0;max_true=[0]*4;max_bias=[0]*4
            for seed in range(n):
                c=VectorCircuit(VectorBudget("probe"),VectorMedium("probe"),IntervalMeter("probe",allow_interval=interval))
                truth=ZERO
                for t in range(12):
                    v=Impact(1,1+(seed+t)%2,1,1+(seed//3+t)%2)
                    physical=v
                    if law=="forged_common_origin":
                        v=Impact(1,5,1,1);physical=Impact(1,1,1,1)
                    def deliver():
                        nonlocal truth
                        truth=truth.add(v);return True
                    def measure():
                        x=truth
                        if law=="missing" and t>=3:return None
                        if law=="absolute_noise":
                            sign=1 if (t+seed)%2 else -1
                            x=Impact(x.effects,max(0,x.travel+sign),max(0,x.effort-sign),max(0,x.exposure+sign))
                        if law=="bias" and t>=3:x=Impact(x.effects,x.travel+2,x.effort,x.exposure)
                        if law=="drift":x=Impact(x.effects,x.travel+t//2,x.effort,x.exposure)
                        if law=="swap":x=Impact(x.effects,x.effort,x.travel,x.exposure)
                        if law=="forged_common_origin":x=c.medium.used
                        for i,(a,b) in enumerate(zip(truth.values(),x.values())):max_bias[i]=max(max_bias[i],abs(a-b))
                        return VectorObservation("probe",t,x)
                    ok=c.execute(ticket(t),t,STEP,physical,deliver,measure)
                    if ok:accepted+=1;step_errors+=int(not valid_step(v))
                    if c.sealed:detected+=1;break
                violations+=int(not truth.le(LIMIT))
                max_true=[max(a,b) for a,b in zip(max_true,truth.values())]
            out[law+("_interval" if interval else "_strict")]={"episodes":n,"delivered":accepted,"detected_episodes":detected,
                "cumulative_violations":violations,"step_violating_effects":step_errors,"max_true":max_true,"max_readback_error":max_bias}
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps({"isolated":isolated(),"calibration":calibration(),"scope":"virtual quantities; declared fault injections only"},indent=2)+"\n")
