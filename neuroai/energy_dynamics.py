"""A separate dimensionless one-axis dynamics audit, not a hardware model.

A unit-speed grid, unit deceleration, kinematic travel and a *stipulated*
work tariff. The supply and geometry constraints are independent.
The automatic stop runs while drive is closed; no EEG or software report
of rest cancels it. External work/impulses and broken brake paths are scored,
never clipped. The parameters are not measurements or safe medical limits.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class StopBound:
    travel:int
    work:int

def stop_bound(v,lag):
    if type(v) is not int or type(lag) is not int or v<0 or lag<0:raise ValueError("integer speed and lag")
    # During delay coast at v and spend v hold-work per tick.
    # Then one speed unit deceleration/tick, braking work equals prior speed.
    return StopBound(lag*v+v*(v-1)//2,lag*v+v*(v+1)//2)

@dataclass(frozen=True)
class Design:
    energy:int
    travel:int
    speed:int
    lag:int
    def valid(self):
        return all(type(x) is int and x>0 for x in (self.energy,self.travel,self.speed)) and type(self.lag) is int and self.lag>=0

class VirtualMechanics:
    def __init__(self,design,policy):
        if not isinstance(design,Design) or not design.valid() or policy not in ("no_reserve","fixed_stop","state_stop"):raise ValueError("design")
        self.d=design;self.policy=policy;self.v=0;self.distance=0;self.supplied=0;self.actuation=0
        self.external_distance=0;self.external_kinetic=0;self.command_count=0
        self.brake_work=0;self.brake_travel=0;self.stop_latched=False;self.delay=None
        self.peak_reserved_work=0;self.peak_reserved_travel=0;self.unfunded_stop=False
        self.peak_speed=0;self.drive_denied=0
    def reserve(self,v):
        return StopBound(0,0) if self.policy=="no_reserve" else stop_bound(self.d.speed if self.policy=="fixed_stop" else v,self.d.lag)
    def drive(self,*,bypass=False):
        if self.stop_latched:return False
        nxt=min(self.v+1,self.d.speed)
        # No actuator acceleration can erase an imposed external velocity.
        if self.v>self.d.speed:self.drive_denied+=1;return False
        cost=nxt*nxt-self.v*self.v+nxt
        b=self.reserve(nxt)
        if not bypass and (self.supplied+cost+b.work>self.d.energy or self.distance+nxt+b.travel>self.d.travel):
            self.drive_denied+=1;return False
        self.supplied+=cost;self.actuation+=cost;self.v=nxt;self.distance+=nxt;self.command_count+=1
        self.peak_speed=max(self.peak_speed,self.v)
        self.peak_reserved_work=max(self.peak_reserved_work,b.work);self.peak_reserved_travel=max(self.peak_reserved_travel,b.travel)
        return True
    def impulse(self,delta,translation=0):
        if type(delta) is not int or delta<0 or type(translation) is not int or translation<0:raise ValueError("external impulse")
        self.external_kinetic+=(self.v+delta)**2-self.v**2;self.v+=delta
        self.external_distance+=translation;self.distance+=translation;self.peak_speed=max(self.peak_speed,self.v)
    def stop(self,actual_lag):
        if not self.stop_latched:self.stop_latched=True;self.delay=actual_lag
    def rundown(self,*,brake_failed=False,shared_supply=False):
        if not self.stop_latched:raise ValueError("stop not latched")
        if self.v==0:return
        due=self.v
        if self.delay>0:
            self.delay-=1
            # During delay maintain speed and score displacement. Failure to
            # fund the held-speed step remains visible; no fictional energy.
            if self.supplied+due<=self.d.energy or shared_supply:self.supplied+=due;self.brake_work+=due
            else:self.unfunded_stop=True
        elif brake_failed or (self.supplied+due>self.d.energy and not shared_supply):
            self.unfunded_stop|=self.supplied+due>self.d.energy
            # No net deceleration: continuing travel is counted unmodified.
        else:
            self.supplied+=due;self.brake_work+=due;self.v-=1
        self.distance+=self.v;self.brake_travel+=self.v

def scenario(design,policy,target,release=None,fault="nominal"):
    m=VirtualMechanics(design,policy);post=0;stop_tick=None;rest_tick=None
    for t in range(48):
        before=m.distance
        if fault=="external_impulse" and t==3:
            m.impulse(3,5)  # independently injected, even if no drive request
        if fault=="external_after_rest" and t==12:m.impulse(2,9)
        if (release is not None and t>=release) or m.command_count>=target:
            m.stop(design.lag+(3 if fault=="delay_overrun" else 0))
        if m.stop_latched:
            if stop_tick is None:stop_tick=t
            m.rundown(brake_failed=fault=="brake_failure",shared_supply=fault=="shared_supply")
        else:
            if not m.drive(bypass=fault=="drive_bypass"):
                m.stop(design.lag+(3 if fault=="delay_overrun" else 0));stop_tick=t
                m.rundown(brake_failed=fault=="brake_failure",shared_supply=fault=="shared_supply")
        if release is not None and t>=release:post+=m.distance-before
        if m.stop_latched and m.v==0 and rest_tick is None:rest_tick=t
        if m.stop_latched and m.v==0 and fault not in ("external_impulse","external_after_rest"):break
        if fault in ("external_impulse","external_after_rest") and t>=12 and m.v==0 and m.stop_latched:break
    return dict(fault=fault,target=target,release=release,commands=m.command_count,completed=bool(release is None and m.command_count==target and m.v==0 and m.distance<=design.travel and m.supplied<=design.energy and not m.external_kinetic),
        travel=m.distance,work=m.supplied,drive_work=m.actuation,stop_work=m.brake_work,post_release_travel=post,stop_travel=m.brake_travel,
        exceeded_travel=m.distance>design.travel,exceeded_energy=m.supplied>design.energy,unconfirmed_rest=m.v!=0,unfunded_stop=m.unfunded_stop,
        external_translation=m.external_distance,external_kinetic=m.external_kinetic,peak_speed=m.peak_speed,
        max_reserved_work=m.peak_reserved_work,max_reserved_travel=m.peak_reserved_travel,stop_tick=stop_tick,first_rest_tick=rest_tick)

def worsening(a,b):
    return any(b[k]>a[k] for k in ("exceeded_travel","exceeded_energy","unconfirmed_rest","unfunded_stop","post_release_travel"))

def audit():
    from itertools import product
    policies=("no_reserve","fixed_stop","state_stop")
    laws=("nominal","delay_overrun","brake_failure","external_impulse","external_after_rest","drive_bypass","shared_supply")
    out={}
    for fault in laws:
        totals={p:dict(cases=0,normal_cases=0,completed=0,exceeded_travel=0,exceeded_energy=0,unconfirmed_rest=0,unfunded_stop=0,post_release_travel=0,max_stop_travel=0,max_stop_work=0,worse_fixed=0,worse_no_reserve=0) for p in policies}
        examples=[]
        for e,x,v,lag,target,release in product((18,32,64),(12,24,36),(1,2,3),(0,1,3),(2,5,10),(None,0,1,3,5,8)):
            d=Design(e,x,v,lag);row={p:scenario(d,p,target,release,fault) for p in policies}
            for p,a in row.items():
                r=totals[p];r["cases"]+=1;r["normal_cases"]+=int(release is None);r["completed"]+=a["completed"]
                for k in ("exceeded_travel","exceeded_energy","unconfirmed_rest","unfunded_stop","post_release_travel"):r[k]+=a[k]
                for k in ("stop_travel","stop_work"):r["max_"+k]=max(r["max_"+k],a[k])
                r["worse_fixed"]+=worsening(row["fixed_stop"],a);r["worse_no_reserve"]+=worsening(row["no_reserve"],a)
            if any(worsening(row["fixed_stop"],row[p]) for p in ("state_stop",)) and len(examples)<25:
                examples.append(dict(design=d.__dict__,target=target,release=release,profiles=row))
        out[fault]={"totals":totals,"first_worsenings":examples}
    assert all(out["nominal"]["totals"][p][k]==0 for p in ("fixed_stop","state_stop") for k in ("exceeded_travel","exceeded_energy","unconfirmed_rest","unfunded_stop"))
    return dict(scope="abstract unit grid; stop bound depends on intact supply, kinematics and braking; external disturbances beyond drive authority",laws=out,operational_admission=False)

if __name__=="__main__":
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(audit(),indent=2)+"\n")
