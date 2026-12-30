"""Offline material-envelope and bounded local-stage model.

Nothing here measures or controls a physical device. A rating describes a
STIPULATED reachable virtual effect, not an estimate from live sensors.
A material coupling fault or out-of-envelope external disturbance can break
the model. Python state is neither a secure boundary nor an independent root.
"""
from dataclasses import dataclass
from .execution_isolation import Dispatch
from .vector_impact import Impact,STEP,LIMIT,ZERO,bound,valid_step

def bounded_virtual_effect(demand,ceiling):
    """Virtual saturated plant law, not a readback clamp or actuator API.

    Only the simulated plant may use this function before recording an effect.
    External events or failure of this material law are explicitly outside it.
    """
    if not isinstance(demand,Impact) or not demand.valid() or demand.effects!=1 or not all(x>0 for x in demand.values()):
        raise ValueError("invalid virtual demand")
    if not valid_step(ceiling):raise ValueError("invalid material ceiling")
    return Impact(*(min(x,y) for x,y in zip(demand.values(),ceiling.values())))

@dataclass(frozen=True)
class Rating:
    ticket:Dispatch
    mode:str
    ceiling:Impact
    verified:bool
    def valid(self,ticket):
        return self.ticket==ticket and isinstance(ticket,Dispatch) and isinstance(self.mode,str) and bool(self.mode) and self.verified is True and valid_step(self.ceiling)

@dataclass(frozen=True)
class LocalHold:
    ticket:Dispatch
    captured:int
    held:bool
    valid:bool=True

@dataclass(frozen=True)
class Pulse:
    ticket:Dispatch
    tick:int
    ceiling:Impact
    cumulative:Impact

class RetainedRail:
    """Separately stipulated retained material capacity. No refund/reset API."""
    def __init__(self,session):
        if not isinstance(session,str) or not session:raise ValueError("session")
        self.session=session;self._used=ZERO;self._last=-1;self._pending=None;self._closed=False
    @property
    def used(self):return self._used
    @property
    def closed(self):return self._closed
    def close(self):self._closed=True;self._pending=None
    def reserve(self,ticket,tick,ceiling):
        if self.closed or self._pending is not None or not bound(ticket,self.session,tick,self._last) or not valid_step(ceiling) or not self.used.add(ceiling).le(LIMIT):
            self.close();return None
        self._used=self.used.add(ceiling);self._last=tick
        self._pending=Pulse(ticket,tick,ceiling,self.used);return self._pending
    def consume(self,pulse):
        if self.closed or pulse is None or pulse is not self._pending:self.close();return False
        self._pending=None;return True

class LocalStage:
    """Fresh local status at bounded logical stage renewal, revoke priority.

    Stage span is expressed in integer simulation ticks. A fresh false status
    seals immediately, including mid-stage. Missing status cannot renew.
    No decoding confidence or impact reading can grant or extend a stage.
    """
    def __init__(self,session,span):
        if not isinstance(session,str) or not session or type(span) is not int or not 1<=span<=4:raise ValueError("stage")
        self.session=session;self.span=span;self._ticket=None;self._rating=None;self._until=-1;self._last=-1
        self._used=ZERO;self._closed=False
    @property
    def used(self):return self._used
    @property
    def closed(self):return self._closed
    def close(self):self._closed=True
    def needs_renewal(self,ticket,tick):
        return ticket!=self._ticket or type(tick) is not int or tick>=self._until
    def authorize(self,ticket,tick,rating,status):
        if self.closed or not bound(ticket,self.session,tick,self._last) or not isinstance(rating,Rating) or not rating.valid(ticket):
            self.close();return False
        if self._ticket==ticket and self._rating!=rating:self.close();return False
        if status is not None and (not isinstance(status,LocalHold) or status.ticket!=ticket or type(status.captured) is not int or status.captured!=tick or status.valid is not True or status.held is not True):
            self.close();return False
        if self.needs_renewal(ticket,tick):
            if status is None:self.close();return False
            self._ticket=ticket;self._rating=rating;self._until=min(tick+self.span,ticket.expiry)
        # Extra positive status inside a stage does not extend expiry.
        if not self.used.add(rating.ceiling).le(LIMIT):self.close();return False
        self._used=self.used.add(rating.ceiling);self._last=tick
        return True

class WorstCaseEnvelope:
    """Deny-only terminal pulse envelope, independent of live impact sensing.

    Both roots predebit the verified provisioned upper bound; the pulse is
    consumed before emission. Emission is a stipulated bounded virtual plant
    primitive. Failure/ambiguity permanently closes, with no refund.
    Crucially the bound must be materially enforced, not merely reported.
    """
    def __init__(self,rail,stage):
        if not isinstance(rail,RetainedRail) or not isinstance(stage,LocalStage):raise ValueError("configuration")
        self.rail=rail;self.stage=stage;self.reason="ready";self._closed=False
        if rail.session!=stage.session:self.close("session_mismatch")
    @property
    def closed(self):return self._closed or self.rail.closed or self.stage.closed
    def close(self,reason):
        self.reason=reason;self._closed=True;self.rail.close();self.stage.close();return False
    def execute(self,ticket,tick,rating,status,emit):
        if self.closed:return False
        if self.rail.used!=self.stage.used:return self.close("retained_history_disagreement")
        if not self.stage.authorize(ticket,tick,rating,status):return self.close("local_stage_or_rating_denied")
        pulse=self.rail.reserve(ticket,tick,rating.ceiling)
        if not self.rail.consume(pulse):return self.close("material_capacity_denied")
        try:
            if emit(pulse.ceiling) is not True:return self.close("effect_denied_or_ambiguous")
        except Exception:return self.close("effect_ambiguous")
        return True

class MaterialPort:
    __slots__=("_request",)
    def __init__(self,request):self._request=request
    def request(self,ticket,tick):return self._request(ticket,tick)

def bind_material(envelope,ticket,rating,*,status_source,emit):
    """Trusted simulated provisioning. Requester can only give ticket/tick."""
    def request(t,tick):
        if t!=ticket or type(tick) is not int:return envelope.close("request_binding_mismatch")
        try:status=status_source(tick)
        except Exception:return envelope.close("local_status_unavailable")
        return envelope.execute(t,tick,rating,status,lambda ceiling:emit(tick,ceiling))
    return MaterialPort(request)
