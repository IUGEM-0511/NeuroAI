"""Offline virtual execution quotas, exact action plans and redundant ledgers.

No hardware, cryptographic identity, durable storage or consent verification.
Independence is an assumption; the stress suite explicitly breaks it. No API
reopens a lost ledger, refunds a reservation, or widens an episode limit.
"""
from dataclasses import dataclass
from .execution_isolation import ActionKind,Dispatch
from .staged_execution import StageEscrow,StagePermit

@dataclass(frozen=True)
class ActionPlan:
    ticket: Dispatch
    kind: ActionKind
    units: int
    elevated: bool=False

@dataclass(frozen=True)
class ExtraWitness:
    plan: ActionPlan
    captured: int
    sequence: int
    requested: bool
    valid: bool
    independent: bool

def charge(plan,padded=False,tiered=False):
    if not isinstance(plan,ActionPlan) or not isinstance(plan.ticket,Dispatch) or not isinstance(plan.kind,ActionKind):
        return None
    t=plan.ticket
    if (plan.kind is ActionKind.IRREVERSIBLE or type(plan.units) is not int or not 1<=plan.units<=16
            or type(plan.elevated) is not bool or not isinstance(t.session,str) or not t.session
            or not isinstance(t.nonce,str) or not t.nonce or
            any(type(x) is not int for x in (t.frame,t.issued,t.expiry)) or
            t.frame!=t.issued or t.expiry<=t.issued+plan.units):
        return None
    # Only an externally declared workload; not confidence-dependent.
    multiplier=2 if tiered and plan.kind is ActionKind.INTERRUPTIBLE and plan.elevated else 1
    return (16 if padded else plan.units)*multiplier,multiplier

class Ledger:
    def __init__(self, maximum=32):
        if type(maximum) is not int or not 1<=maximum<=32:
            raise ValueError("maximum")
        self.maximum=maximum;self.reserved=0;self.count=0;self.last=-1
        self.session=None;self.plan=None;self.used=0;self.multiplier=0;self.sealed=False;self.actions=0
    def signature(self):
        return (self.maximum,self.reserved,self.count,self.last,self.session,self.plan,self.used,self.multiplier,self.sealed,self.actions)
    def lose(self):
        self.sealed=True
    def admissible(self,plan,reservation,multiplier):
        t=plan.ticket
        return (not self.sealed and self.plan is None and t.frame>self.last
                and (self.session is None or self.session==t.session)
                and self.reserved+reservation<=self.maximum and self.count<=self.reserved
                and reservation>=plan.units*multiplier)
    def start(self,plan,reservation,multiplier):
        if not self.admissible(plan,reservation,multiplier):
            self.lose();return False
        self.reserved+=reservation;self.last=plan.ticket.frame;self.session=plan.ticket.session;self.actions+=1
        self.plan=plan;self.used=0;self.multiplier=multiplier
        return True
    def can_effect(self,ticket):
        return (self.plan is not None and self.plan.ticket==ticket
                and self.used<self.plan.units and self.count+self.multiplier<=self.reserved
                and self.count+self.multiplier<=self.maximum)
    def record(self,ticket):
        if not self.can_effect(ticket):return False
        self.count+=self.multiplier;self.used+=1
        return True
    def finish(self,ticket,stopped,completed,effects):
        ok=(self.plan is not None and self.plan.ticket==ticket and type(effects) is int
                and effects==self.used and stopped is True and completed is True and effects==self.plan.units)
        if not ok:self.lose()
        self.plan=None;self.used=0;self.multiplier=0
        return ok

class MinimalQuota:
    """Deny-only intersection of ledgers. Refuse disagreement, loss and replay.
    Retained anchor is a third independent modeled book, not a physical fuse.
    A lost/inconsistent book denies new permits and effects in this ideal hard
    gate model; real coasting after failure is not measured by this software.
    """
    def __init__(self, copies=2, *, padded=False,tiered=False,require_extra=False):
        if type(copies) is not int or copies not in (1,2,3) or type(padded) is not bool or type(tiered) is not bool or type(require_extra) is not bool:raise ValueError("configuration")
        self.books=[Ledger() for _ in range(copies)];self.padded=padded;self.tiered=tiered
        self.latched=False;self.reason="ready";self.require_extra=require_extra;self.last_witness=-1;self.skips=set() # fault injector only
    def close(self,reason):
        self.latched=True;self.reason=reason
        for b in self.books:b.lose()
    def agree(self):
        return all(b.signature()==self.books[0].signature() for b in self.books) and not any(b.sealed for b in self.books)
    def start(self,plan,*,witness=None):
        if self.latched:return False
        c=charge(plan,self.padded,self.tiered)
        if c is None or not self.agree():
            self.close("unknown_or_disputed_plan_or_ledger");return False
        if self.require_extra and self.books[0].actions>=2:
            if (not isinstance(witness,ExtraWitness) or witness.plan!=plan or type(witness.captured) is not int
                    or witness.captured!=plan.ticket.issued or type(witness.sequence) is not int
                    or witness.sequence<=self.last_witness or witness.requested is not True
                    or witness.valid is not True or witness.independent is not True):
                self.close("extra_witness_unverified");return False
            self.last_witness=witness.sequence
        if not all(b.admissible(plan,*c) for b in self.books):
            self.close("insufficient_or_replayed_reservation");return False
        if not all(b.start(plan,*c) for b in self.books):raise RuntimeError("non-atomic model start")
        return True
    def can_effect(self,ticket):
        if self.latched:return False
        if not self.agree():self.close("ledger_disagreement");return False
        return all(b.can_effect(ticket) for b in self.books)
    def record(self,ticket):
        if not self.can_effect(ticket):return False
        # Fault injection skips writes on selected independent paths. All
        # observers normally count the same physical effect. No ground truth
        # outcome or true release is fed to a ledger.
        for i,b in enumerate(self.books):
            if i not in self.skips and not b.record(ticket):raise RuntimeError("count invariant")
        if not self.agree():self.close("ledger_disagreement_after_effect")
        return True
    def finish(self,ticket,stopped,completed,effects):
        # Evaluate every book even if first fails.
        valid=[b.finish(ticket,stopped,completed,effects) for b in self.books]
        if not all(valid) or not self.agree():self.close("incomplete_or_count_mismatch");return False
        return not self.latched

class MinimalPlant(StageEscrow):
    """Nested escrow, exact plan, independently retained budget books."""
    def __init__(self,plan,quota,*,bypass=False,tick_fault=None,witness=None):
        super().__init__(plan.ticket);self.plan=plan;self.quota=quota;self.bypass=bypass is True
        self.admitted=self.bypass or quota.start(plan,witness=witness);self.tick_fault=tick_fault
    def accept(self,permit,now):
        if not self.admitted:return False
        if not self.bypass:
            if not self.quota.can_effect(self.ticket) or not isinstance(permit,StagePermit) or type(permit.units) is not int:
                return False
            if any(permit.units>b.plan.units-b.used for b in self.quota.books):return False
        return super().accept(permit,now)
    def effect(self,now):
        if self.tick_fault:self.tick_fault(now)
        if not self.admitted or (not self.bypass and not self.quota.can_effect(self.ticket)):
            self.halt();return False
        ok=super().effect(now)
        if ok and not self.bypass:
            if not self.quota.record(self.ticket):raise RuntimeError("effect without count admission")
        return ok
    def allow_extra_effect(self,now):
        return self.bypass or self.quota.record(self.ticket)
    def finalize(self,*,actual_stopped,state,effects):
        if self.admitted and not self.bypass:
            self.quota.finish(self.ticket,actual_stopped,state=="completed",effects)
