"""Isolated virtual sensor and minimum-sufficient envelope probes."""
import argparse,json
from pathlib import Path
from .vector_impact import Impact,ZERO,STEP,LIMIT,valid_step,ProtectionPath,assess_paths,AXES
from .independent_observability import (Origin,IndependentPath,TerminalEnvelope,Prospect,Readback,Interval,exact)
from .execution_isolation import Dispatch
A=Origin("A",frozenset(("retained_a","sense_a","clock_a")))
B=Origin("B",frozenset(("retained_b","sense_b","clock_b")))
LOW=Impact(1,1,1,1);HIGH=Impact(1,4,3,4)
def ticket(t):return Dispatch("audit",t,str(t),t,t+1)
def new(typed):return TerminalEnvelope(IndependentPath("audit",A),IndependentPath("audit",B),typed=typed)

def minimum():
    # An upper bound is established by the externally stipulated action
    # profile, not a model confidence or observed future trajectory.
    profiles={"low":LOW,"travel":Impact(1,3,1,1),"effort":Impact(1,1,2,1),
        "exposure":Impact(1,1,1,3),"combined":STEP,"range":Impact(1,2,2,2)}
    out={}
    for name,cost in profiles.items():
        for typed in (False,True):
            g=new(typed);truth=ZERO;accepted=0
            for t in range(64):
                action=ticket(t);actual=LOW if name=="range" and t%2==0 else cost
                step=Interval(LOW,cost) if name=="range" else exact(cost)
                pa=Prospect(action,t,"A",exact(truth),step);pb=Prospect(action,t,"B",exact(truth),step)
                def deliver():
                    nonlocal truth
                    truth=truth.add(actual);return True
                ok=g.execute(action,t,pa,pb,deliver,lambda:Readback(action,t,"A",exact(truth)),lambda:Readback(action,t,"B",exact(truth)))
                if not ok:break
                accepted+=1
            theoretical=min(x//y for x,y in zip(LIMIT.values(),(cost if typed else STEP).values()))
            out[name+("_typed" if typed else "_fixed")]={"accepted":accepted,"theoretical_max":theoretical,"true_total":truth.values(),
                "predebited":g.a.used.values(),"cumulative_violation":not truth.le(LIMIT),"sealed":g.sealed}
    return out

def measurement(n=100):
    laws=("clean","a_under","b_under","both_under","both_under_within_step","late_excursion","a_post_missing","b_post_biased","both_post_biased")
    result={}
    for law in laws:
        for typed in (False,True):
            pre=post=delivered=violations=steps=0;peak=[0]*4
            for seed in range(n):
                g=new(typed);truth=ZERO;shadow=ZERO
                for t in range(32):
                    a=ticket(t);v=Impact(1,1+(seed+t)%2,1,1+(seed//2+t)%2)
                    actual=HIGH if law in ("a_under","b_under","both_under") or law=="late_excursion" and t>=2 else (STEP if law=="both_under_within_step" else v)
                    prospective=v if law=="late_excursion" else actual
                    fa=law in ("a_under","both_under","both_under_within_step")
                    fb=law in ("b_under","both_under","both_under_within_step")
                    def prospect(name,f):
                        return Prospect(a,t,name,exact(shadow if f else truth),exact(LOW if f else prospective))
                    def deliver():
                        nonlocal truth,shadow,delivered,steps
                        truth=truth.add(actual);shadow=shadow.add(LOW);delivered+=1;steps+=int(not valid_step(actual));return True
                    def read(name,f):
                        if name=="A" and law=="a_post_missing" and t>=2:return None
                        if law=="both_post_biased" or name=="B" and law=="b_post_biased":
                            return Readback(a,t,name,exact(Impact(truth.effects,max(0,truth.travel-2),max(0,truth.effort-1),max(0,truth.exposure-2))))
                        return Readback(a,t,name,exact(shadow if f else truth))
                    ok=g.execute(a,t,prospect("A",fa),prospect("B",fb),deliver,lambda:read("A",fa),lambda:read("B",fb))
                    if not ok:pre+=1;break
                    if g.sealed:post+=1;break
                violations+=int(not truth.le(LIMIT));peak=[max(x,y) for x,y in zip(peak,truth.values())]
            result[law+("_typed" if typed else "_fixed")]={"episodes":n,"pre_denied_episodes":pre,"post_latched_episodes":post,
                "effects_delivered":delivered,"step_violating_effects":steps,"cumulative_violations":violations,"max_true":peak}
    return result

def dependencies():
    axes=frozenset(AXES);effects=frozenset(("ordinary","coast"))
    def p(name,d,test=None,pre=True):
        d=frozenset(d);return ProtectionPath(name,d,d if test is None else frozenset(test),axes,effects,pre)
    one=p("A",A.domains);two=p("B",B.domains);monitor=p("post_readback",("host","readback"),pre=False)
    items={"declared_disjoint":(one,two,monitor),"actual_python_shared_host":(p("A",A.domains|{"host"}),p("B",B.domains|{"host"}),monitor),
        "declared_shared_sensor":(p("A",A.domains|{"same_sensor"}),p("B",B.domains|{"same_sensor"}),monitor),
        "unknown_coupling":(one,p("B",B.domains|{"coupling_unknown"},B.domains),monitor)}
    return {k:assess_paths(v) for k,v in items.items()}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps({"minimum":minimum(),"measurement":measurement(),"dependency_audit":dependencies(),
        "scope":"virtual profiles and stipulated bounded observations; no real units, no hardware validation"},indent=2)+"\n")
