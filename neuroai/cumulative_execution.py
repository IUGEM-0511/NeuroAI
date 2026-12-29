"""Independent cumulative virtual effect quota. Offline only, no hardware.
A retained quota is deliberately monotone: rollback, frame changes and
software recovery cannot refund capacity. Inputs are modeled observations.
"""
from dataclasses import dataclass
from .execution_isolation import Dispatch
from .staged_execution import StageEscrow

@dataclass(frozen=True)
class Renewal:
    ticket: Dispatch
    captured: int
    sequence: int
    requested: bool
    valid: bool
    independent: bool

class CumulativeQuota:
    """Separate plant-side supervisor; one episode, no reset/refund API.

    The base and lifetime ceiling are declared abstract model units.
    An expressly separate renewal may add a bounded amount only when the
    previous action was independently stopped and completed. It cannot
    create or replace a parent authorization. This is not authentication
    or an actual hardware counter/persistent-storage implementation.
    """
    def __init__(self, base, ceiling, *, step=16, renewal=False):
        if (any(type(x) is not int for x in (base,ceiling,step)) or not 0<step<=base<=ceiling<=1000
            or type(renewal) is not bool):
            raise ValueError("invalid quota")
        self._base=base;self._ceiling=ceiling;self._limit=base;self._step=step;self._renewal=renewal
        self.reserved=0;self.effects=0;self.renewals=0;self.last_sequence=-1;self.last_frame=-1
        self.session=None;self.active=None;self.active_units=0;self.active_effects=0;self.latched=False
        self.reason="ready";self.previous_stopped=True;self.previous_complete=False
    @property
    def limit(self): return self._limit
    @property
    def ceiling(self): return self._ceiling
    @property
    def remaining(self): return self._limit-self.reserved
    def close(self,reason):
        self.latched=True; self.reason=reason
    def begin(self,ticket, units, now, *, witness=None):
        if self.latched:return False
        if (self.active is not None or not self.previous_stopped or not isinstance(ticket,Dispatch) or
            type(now) is not int or type(units) is not int or not 1<=units<=100 or
            not isinstance(ticket.session,str) or not ticket.session or
            not isinstance(ticket.nonce,str) or not ticket.nonce or
            any(type(x) is not int for x in (ticket.frame,ticket.issued,ticket.expiry)) or
            now!=ticket.issued or ticket.expiry<=now+units or ticket.frame<=self.last_frame or
            (self.session is not None and ticket.session!=self.session)):
            self.close("invalid_or_overlapping_reservation");return False
        if self.remaining<units:
            # New explicit bound witness, never ordinary held-state alone.
            if (not self._renewal or not self.previous_complete or not isinstance(witness,Renewal) or
                witness.ticket!=ticket or type(witness.captured) is not int or witness.captured!=now or
                type(witness.sequence) is not int or witness.sequence<=self.last_sequence or
                witness.requested is not True or witness.valid is not True or witness.independent is not True or
                self._limit+self._step>self._ceiling or self.remaining+self._step<units):
                self.close("quota_exhausted_or_renewal_unverified");return False
            self.last_sequence=witness.sequence;self._limit+=self._step;self.renewals+=1
        self.active=ticket;self.active_units=units;self.active_effects=0
        self.session=ticket.session;self.last_frame=ticket.frame
        self.reserved+=units;self.previous_stopped=False;self.previous_complete=False
        self.reason="reserved";return True
    def can_effect(self,ticket):
        # An already-open allocation remains available only as modeled
        # residual effects after veto; no additional allocation is created.
        return (self.active is not None and self.active==ticket and
            self.active_effects<self.active_units and self.effects<self._limit and self.effects<self._ceiling)
    def record(self,ticket):
        if not self.can_effect(ticket):return False
        self.active_effects+=1;self.effects+=1
        return True
    def finish(self,ticket,*,stopped,completed,effects):
        if self.active is None or self.active!=ticket or type(effects) is not int or effects!=self.active_effects:
            self.close("independent_count_mismatch");return False
        self.previous_stopped=stopped is True
        self.previous_complete=completed is True and self.previous_stopped and effects==self.active_units
        self.active=None
        if not self.previous_complete:self.close("terminal_or_incomplete_action")
        return self.previous_complete
    def state_lost(self):
        # Simulate loss of the independent retained counter: do not recreate a
        # new allowance. External/manual physical inspection is future work.
        self.close("quota_state_unknown")

class QuotaPlant(StageEscrow):
    """Stage escrow nested inside a retained action allocation.
    Independent count covers normal advance and modeled extra coast.
    """
    def __init__(self,ticket,bank,units,*,witness=None,bypass=False):
        super().__init__(ticket);self.bank=bank;self.bypass=bypass is True
        self.admitted=True if self.bypass else bank.begin(ticket,units,ticket.issued,witness=witness)
    def accept(self,permit,now):
        if not self.admitted:return False
        if not self.bypass and (self.bank.latched or not self.bank.can_effect(self.ticket) or
            type(getattr(permit,"units",None)) is not int or permit.units>self.bank.active_units-self.bank.active_effects):
            return False
        return super().accept(permit,now)
    def effect(self,now):
        if not self.admitted or (not self.bypass and not self.bank.can_effect(self.ticket)):
            self.halt();return False
        ok=super().effect(now)
        if ok and not self.bypass:
            if not self.bank.record(self.ticket):raise RuntimeError("quota count invariant")
        return ok
    def allow_extra_effect(self,now):
        # Physical stage cap failure may still be limited by this separate
        # cumulative cap. Explicit bypass counterexample breaks both layers.
        return self.bypass or self.bank.record(self.ticket)
    def finalize(self,*,actual_stopped,state,effects):
        if self.admitted and not self.bypass:
            self.bank.finish(self.ticket,stopped=actual_stopped,completed=state=="completed",effects=effects)
