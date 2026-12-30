"""Offline abstract impact envelopes and independence evidence, not hardware.

No units or thresholds are clinically or physically calibrated. Four distinct
nonnegative cumulative dimensions are never exchanged or refunded. Python
objects are not secure privilege boundaries or independently retained media.
"""
from dataclasses import dataclass, astuple
from itertools import combinations
from .execution_isolation import Dispatch

AXES=("effects","travel","effort","exposure")
@dataclass(frozen=True)
class Impact:
    effects:int
    travel:int
    effort:int
    exposure:int
    def valid(self):
        return all(type(x) is int and x>=0 for x in astuple(self))
    def le(self,other):
        return isinstance(other,Impact) and self.valid() and other.valid() and all(a<=b for a,b in zip(astuple(self),astuple(other)))
    def add(self,other):
        if not isinstance(other,Impact) or not self.valid() or not other.valid():raise ValueError("invalid impact")
        return Impact(*(a+b for a,b in zip(astuple(self),astuple(other))))
    def values(self):return astuple(self)

ZERO=Impact(0,0,0,0)
LIMIT=Impact(32,48,32,48)
STEP=Impact(1,3,2,3)
# Absolute cumulative error bounds, NOT a per-effect allowance. Exact event
# count is assumed known by this simulated independent observation.
TOLERANCE=Impact(0,1,1,1)

def valid_step(cost):
    return isinstance(cost,Impact) and cost.valid() and cost.effects==1 and all(x>0 for x in cost.values()) and cost.le(STEP)

@dataclass(frozen=True)
class VectorReceipt:
    ticket:Dispatch
    tick:int
    cost:Impact
    cumulative:Impact

class VectorBudget:
    """Predebit conservative upper bound, no credits or reset."""
    def __init__(self,session):
        if not isinstance(session,str) or not session:raise ValueError("session")
        self.session=session;self._used=ZERO;self._last=-1;self._pending=None;self._sealed=False
    @property
    def used(self):return self._used
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True;self._pending=None
    def reserve(self,ticket,tick,cost):
        if (self.sealed or self._pending is not None or not bound(ticket,self.session,tick,self._last)
            or not valid_step(cost) or not self.used.add(cost).le(LIMIT)):
            self.seal();return None
        self._used=self.used.add(cost);self._last=tick
        self._pending=VectorReceipt(ticket,tick,cost,self.used);return self._pending
    def consume(self,receipt):
        if self.sealed or receipt is None or receipt is not self._pending:
            self.seal();return False
        self._pending=None;return True

def bound(ticket,session,tick,last):
    return (isinstance(ticket,Dispatch) and ticket.session==session and type(tick) is int
        and type(ticket.issued) is int and type(ticket.expiry) is int
        and ticket.issued<=tick<ticket.expiry and tick>last)

class VectorMedium:
    """Model of materially coupled, independent capacity and step envelope.

    Cost is supplied by the trusted simulated plant, not an AI estimate.
    Real trajectories/forces/exposure need actual independent calibration.
    """
    def __init__(self,session):
        if not isinstance(session,str) or not session:raise ValueError("session")
        self.session=session;self._used=ZERO;self._last=-1;self._sealed=False
    @property
    def used(self):return self._used
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True
    def spend(self,ticket,tick,cost):
        if (self.sealed or not bound(ticket,self.session,tick,self._last) or not valid_step(cost)
            or not self.used.add(cost).le(LIMIT)):
            self.seal();return False
        self._used=self.used.add(cost);self._last=tick;return True

@dataclass(frozen=True)
class VectorObservation:
    session:str
    tick:int
    cumulative:Impact
    valid:bool=True

class IntervalMeter:
    """Cross-check retained debit/physical receipts against absolute readback.

    Uncertainty does not enlarge either quota. A bounded cumulative error may
    be tolerated if the retained physical receipt lies inside every interval.
    Cannot identify a coordinated false physical receipt and false readback.
    """
    def __init__(self,session,*,allow_interval=False):
        if not isinstance(session,str) or not session or type(allow_interval) is not bool:raise ValueError("meter configuration")
        self.session=session;self._tol=TOLERANCE if allow_interval else ZERO
        self._physical=ZERO;self._reserved=ZERO;self._low=ZERO;self._last=-1;self._sealed=False
    @property
    def physical(self):return self._physical
    @property
    def reserved(self):return self._reserved
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True
    def observe(self,observation,ticket,tick,receipt,physical):
        if (self.sealed or not bound(ticket,self.session,tick,self._last) or not isinstance(receipt,VectorReceipt)
            or receipt.ticket!=ticket or receipt.tick!=tick or not valid_step(receipt.cost)
            or self.reserved.add(receipt.cost)!=receipt.cumulative
            or not isinstance(physical,Impact) or not physical.valid()
            or not self.physical.le(physical) or not physical.le(receipt.cumulative)
            or not receipt.cumulative.le(LIMIT)
            or not isinstance(observation,VectorObservation) or observation.session!=self.session
            or type(observation.tick) is not int or observation.tick!=tick or observation.valid is not True
            or not isinstance(observation.cumulative,Impact) or not observation.cumulative.valid()):
            self.seal();return False
        delta=Impact(*(a-b for a,b in zip(physical.values(),self.physical.values())))
        if not valid_step(delta) or not delta.le(receipt.cost):
            self.seal();return False
        obs=observation.cumulative.values();tol=self._tol.values()
        low=Impact(*(max(0,p,x-e) for p,x,e in zip(self._low.values(),obs,tol)))
        high=Impact(*(x+e for x,e in zip(obs,tol)))
        if not low.le(physical) or not physical.le(high):
            self.seal();return False
        self._low=low;self._physical=physical;self._reserved=receipt.cumulative;self._last=tick
        return True

class VectorCircuit:
    """Deny-only additional envelope around existing authorization circuit."""
    def __init__(self,budget,medium,meter):
        self.budget=budget;self.medium=medium;self.meter=meter;self._sealed=False;self.reason="ready"
    @property
    def sealed(self):return self._sealed
    def close(self,reason):
        self._sealed=True;self.reason=reason
        for x in (self.budget,self.medium,self.meter):
            if x is not None:x.seal()
        return False
    def check(self,ticket):
        if self.sealed:return False
        roles=(self.budget,self.medium,self.meter)
        if (not isinstance(ticket,Dispatch) or any(x is None or x.sealed or x.session!=ticket.session for x in roles)
            or self.budget.used!=self.meter.reserved or self.medium.used!=self.meter.physical
            or not self.medium.used.le(self.budget.used)):
            return self.close("retained_vector_state_disagreement")
        return True
    def execute(self,ticket,tick,upper,physical,deliver,measure):
        if not self.check(ticket):return False
        receipt=self.budget.reserve(ticket,tick,upper)
        if not self.budget.consume(receipt):return self.close("vector_debit_denied")
        if not isinstance(physical,Impact) or not physical.le(upper):return self.close("physical_exceeds_reserved_upper")
        if not self.medium.spend(ticket,tick,physical):return self.close("physical_vector_or_step_limit")
        try:
            if deliver() is not True:return self.close("ambiguous_or_denied_effect")
            obs=measure()
        except Exception:return self.close("effect_or_measurement_uncertain")
        if not self.meter.observe(obs,ticket,tick,receipt,self.medium.used):
            self.close("vector_measurement_disagrees")
        # A delivered effect counts even when post-effect verification fails.
        return True

class VectorRequestPort:
    """Requester can supply only a bound ticket and tick; no cost/refill API."""
    __slots__=("_request",)
    def __init__(self,request):self._request=request
    def request(self,ticket,tick):return self._request(ticket,tick)

def bind_request(circuit,ticket,*,upper_source,physical_source,deliver,measure):
    """Trusted simulator wiring; not a permission given to the model."""
    def request(t,tick):
        if t!=ticket or type(tick) is not int:return circuit.close("request_binding_mismatch")
        try:upper=upper_source(tick);physical=physical_source(tick)
        except Exception:return circuit.close("impact_source_unavailable")
        return circuit.execute(t,tick,upper,physical,lambda:deliver(tick),lambda:measure(tick))
    return VectorRequestPort(request)

@dataclass(frozen=True)
class ProtectionPath:
    name:str
    domains:frozenset
    tested:frozenset
    axes:frozenset
    effect_paths:frozenset
    pre_effect:bool

def assess_paths(paths):
    """Structural evidence audit, not a claim of actual independence.

    A monitor is not a pre-effect barrier. No common-domain or untested
    dependency may be silently counted as redundancy. All effect paths and
    axes require at least two qualifying, domain-disjoint preventers.
    """
    paths=tuple(paths);required_axes=set(AXES);required_effects={"ordinary","coast"}
    if any(not isinstance(p,ProtectionPath) for p in paths):raise ValueError("invalid protection path")
    qualified=[p for p in paths if p.pre_effect is True and p.domains and p.tested==p.domains
            and set(p.axes)>=required_axes and set(p.effect_paths)>=required_effects]
    pairs=[(a.name,b.name) for a,b in combinations(qualified,2) if not a.domains&b.domains]
    common={a.name+"|"+b.name:sorted(a.domains&b.domains) for a,b in combinations(paths,2) if a.domains&b.domains}
    return {"qualifying_preventers":[p.name for p in qualified],"disjoint_pairs":pairs,
        "shared_domains":common,"declared_redundancy":bool(pairs),"real_independence_verified":False}
