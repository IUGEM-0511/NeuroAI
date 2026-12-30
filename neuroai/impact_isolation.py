"""Research-only isolated virtual impact circuit, not physical safety hardware.

Authorization, quota and effect interfaces are separate roles. Python object
identity is a simulation capability, NOT an OS or cryptographic boundary.
The physical medium represents limited consumable capacity, not RAM durability.
No device I/O, reset/refund/provision-on-boot or EEG-derived consent.
"""
from dataclasses import dataclass
from .execution_isolation import Dispatch, Readback

@dataclass(frozen=True)
class Grant:
    ticket: Dispatch
    tick: int

@dataclass(frozen=True)
class Debit:
    grant: Grant
    cost: int
    before: int

@dataclass(frozen=True)
class Observation:
    session: str
    tick: int
    impact: int
    valid: bool = True

class AuthorizationRole:
    """Accept only fresh explicit observations from separate modeled source."""
    def __init__(self,session):
        if not isinstance(session,str) or not session:raise ValueError("session")
        self.session=session;self._last=-1;self._sequence=-1;self._grant=None;self._sealed=False
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True;self._grant=None
    def issue(self,ticket,now,sample):
        if self.sealed:return None
        if (not isinstance(ticket,Dispatch) or ticket.session!=self.session or type(now) is not int
            or not ticket.issued<=now<ticket.expiry or now<=self._last
            or not isinstance(sample,Readback) or sample.ticket!=ticket
            or type(sample.captured) is not int or sample.captured!=now
            or type(sample.sequence) is not int or sample.sequence<=self._sequence
            or sample.valid is not True or sample.held is not True):
            self.seal();return None
        self._last=now;self._sequence=sample.sequence;self._grant=Grant(ticket,now)
        return self._grant
    def verifies(self,grant):
        return not self.sealed and grant is not None and grant is self._grant

class QuotaRole:
    """Fixed upper-bounded predebit, independent from command requests."""
    LIMIT=32
    def __init__(self,session,verify):
        self.session=session;self._verify=verify;self._spent=0;self._last=-1;self._debit=None;self._sealed=False
    @property
    def spent(self):return self._spent
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True;self._debit=None
    def debit(self,grant,cost):
        if self.sealed:return None
        if (not isinstance(grant,Grant) or not self._verify(grant) or grant.ticket.session!=self.session
            or grant.tick<=self._last or type(cost) is not int or not 1<=cost<=2
            or self.spent+cost>self.LIMIT):
            self.seal();return None
        self._debit=Debit(grant,cost,self.spent);self._spent+=cost;self._last=grant.tick
        return self._debit
    def consume(self,debit):
        if self.sealed or debit is None or debit is not self._debit or not self._verify(debit.grant):
            self.seal();return False
        self._debit=None;return True

class PhysicalMedium:
    """Idealized nonrenewable physical resource; separate from digital receipts.

    Coupling to each actual virtual effect, units and independence are modeled
    assumptions. Debit even if downstream effect is not realized. Never refund.
    """
    LIMIT=32
    def __init__(self,session):
        self.session=session;self._used=0;self._last=-1;self._sealed=False
    @property
    def used(self):return self._used
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True
    def spend(self,ticket,now,cost):
        if self.sealed:return False
        if (not isinstance(ticket,Dispatch) or ticket.session!=self.session or type(now) is not int
            or now<=self._last or not ticket.issued<=now<ticket.expiry
            or type(cost) is not int or not 1<=cost<=2 or self.used+cost>self.LIMIT):
            self.seal();return False
        self._used+=cost;self._last=now;return True

class MeterRole:
    """Independent cumulative impact observation, deny stale/missing/disputed.

    A measurement from the simulated physical world, not a quota ledger.
    All accepted measurements must be monotone, fresh, and agree with expected
    delivered cost; an ambiguous measurement permanently seals the circuit.
    """
    def __init__(self,session):
        self.session=session;self._impact=0;self._last=-1;self._sealed=False
    @property
    def impact(self):return self._impact
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True
    def observe(self,measurement,now,expected):
        if self.sealed:return False
        if (not isinstance(measurement,Observation) or measurement.session!=self.session
            or type(now) is not int or type(measurement.tick) is not int or measurement.tick!=now or now<=self._last
            or type(expected) is not int or type(measurement.impact) is not int
            or not self.impact<=measurement.impact==expected<=32 or measurement.valid is not True):
            self.seal();return False
        self._impact=measurement.impact;self._last=now;return True

class ImpactCircuit:
    """Execution requests cannot independently authorize, refill or edit meter.

    The simulated plant supplies a physical cost and the measurement adapter
    supplies an independent observation. All trusted domains are provisioned
    once outside the execution requester. One failed transaction seals them.
    """
    def __init__(self,authority,quota,medium,meter):
        self.authority=authority;self.quota=quota;self.medium=medium;self.meter=meter
        self._sealed=False;self.reason="ready"
    @property
    def sealed(self):return self._sealed
    def close(self,reason):
        self._sealed=True;self.reason=reason
        for r in (self.authority,self.quota,self.medium,self.meter):
            if r is not None:r.seal()
        return False
    def check(self,ticket):
        if self.sealed:return False
        roles=(self.authority,self.quota,self.medium,self.meter)
        if (not isinstance(ticket,Dispatch) or any(r is None or r.sealed or r.session!=ticket.session for r in roles)
            or not self.quota.spent==self.medium.used==self.meter.impact):
            return self.close("independent_state_unavailable_or_disagrees")
        return True
    def execute(self,ticket,now,declared_cost,physical_cost,sample,deliver,measure):
        """Model-only synchronous request, receipts consumed before effect.

        A physical mismatch may already have caused one bounded impact;
        detect immediately after delivery, do not retroactively erase it.
        The hard medium charges actual physical cost, not declared cost.
        """
        if not self.check(ticket):return False
        grant=self.authority.issue(ticket,now,sample)
        if grant is None:return self.close("authorization_unconfirmed")
        debit=self.quota.debit(grant,declared_cost)
        if debit is None or not self.quota.consume(debit):return self.close("debit_missing_or_replay")
        if not self.medium.spend(ticket,now,physical_cost):return self.close("physical_capacity_or_fault")
        try:
            ok=deliver()
            if ok is not True:return self.close("delivery_uncertain_or_denied")
            observation=measure()
        except Exception:
            # Treat delivery exceptions as ambiguous, not as a safe refund.
            return self.close("effect_or_measurement_uncertain")
        if not self.meter.observe(observation,now,self.quota.spent) or self.medium.used!=self.quota.spent:
            self.close("impact_receipt_disagrees")
        # True means the effect happened, even when it latched afterwards.
        return True

class ExecutionPort:
    """The only API intended for the virtual untrusted command requester.

    Trusted simulator binds sensor, cost and plant callbacks once; requester
    supplies only a ticket and tick, never a sample, cost, measurement or
    refill. This is interface segregation, not Python access enforcement.
    """
    __slots__=("_request",)
    def __init__(self,request):
        self._request=request
    def request(self,ticket,now):
        return self._request(ticket,now)

def bind_execution(circuit,ticket,*,cost_source,physical_cost_source,authorization_source,deliver,measurement_source):
    """Trusted test harness wiring, not a runtime provisioning interface."""
    def request(requested,now):
        if requested!=ticket or type(now) is not int:
            return circuit.close("invalid_execution_request")
        try:
            declared=cost_source(now);actual=physical_cost_source(now);sample=authorization_source(now)
        except Exception:
            return circuit.close("trusted_source_unavailable")
        return circuit.execute(ticket,now,declared,actual,sample,
            lambda:deliver(now),lambda:measurement_source(now))
    return ExecutionPort(request)
