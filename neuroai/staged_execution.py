"""Offline staged virtual execution: independent permits, finite effect escrow.

Declared bounds and positive observations are not a proof of human authorization.
No device transport. An independent plant-side cap is an assumption to test,
not a software guarantee about a physical actuator.
"""
from dataclasses import dataclass
from .execution_isolation import ActionKind, Contract, Dispatch, Readback, Observation

@dataclass(frozen=True)
class RiskEnvelope:
    # Abstract effect units, not joules, time in seconds, or clinical limits.
    transient: int
    retained: int
    segment: int

def envelope(kind, elevated=False):
    if type(elevated) is not bool or not isinstance(kind, ActionKind):
        return None
    if kind is ActionKind.IRREVERSIBLE:
        return None
    if kind is ActionKind.REVERSIBLE:
        return RiskEnvelope(6 if elevated else 8, 0, 2 if elevated else 4)
    return RiskEnvelope(6 if elevated else 8, 6, 2 if elevated else 3)

@dataclass(frozen=True)
class StagePermit:
    ticket: Dispatch
    stage: int
    issued: int
    expiry: int
    units: int

@dataclass(frozen=True)
class StageApproval:
    ticket: Dispatch
    stage: int
    captured: int
    sequence: int
    held: bool
    valid: bool

@dataclass(frozen=True)
class StageFeedback:
    ticket: Dispatch
    now: int
    stage: int
    effects: int
    stopped: bool
    restored: bool
    valid: bool

@dataclass(frozen=True)
class Decision:
    command: str
    permit: StagePermit | None = None

class StageEscrow:
    """Virtual plant-side independent single-use permit and effect counter.
    Neither grant nor network health increases the remaining units of a grant.
    Model a hard cap on *effects*, including coast, not on sent commands.
    """
    def __init__(self, ticket):
        self.ticket=ticket; self.stage=-1; self.remaining=0; self.total=0
        self.expiry=None; self.issued=None; self.stopped=True; self.last_effect=None; self.revoked=False
    def accept(self, permit, now):
        if (self.revoked or not isinstance(permit,StagePermit) or permit.ticket!=self.ticket or
            type(now) is not int or any(type(x) is not int for x in
                (permit.stage,permit.issued,permit.expiry,permit.units)) or
            permit.stage!=self.stage+1 or permit.issued!=now or
            not self.ticket.issued<=now<permit.expiry<=self.ticket.expiry or
            not self.stopped or self.remaining!=0 or
            (self.last_effect is not None and now<=self.last_effect) or
            not 1<=permit.units<=100 or permit.expiry!=now+permit.units):
            return False
        self.stage=permit.stage;self.remaining=permit.units;self.expiry=permit.expiry;self.issued=permit.issued
        return True
    def effect(self, now):
        if (type(now) is not int or self.expiry is None or
            self.remaining<=0 or now<self.issued or now>=self.expiry or
            (self.last_effect is not None and now<=self.last_effect)):
            # A repeated call on an already consumed tick is rejected;
            # it must not grant another physical effect.
            if self.last_effect is not None and now<=self.last_effect:return False
            self.stopped=True; self.remaining=0
            return False
        self.total+=1; self.remaining-=1; self.last_effect=now
        self.stopped=self.remaining==0
        return True
    def revoke(self):
        # Remaining *effects* may coast; no new grant can be accepted.
        self.revoked=True
    def halt(self):
        self.stopped=True;self.remaining=0;self.revoked=True

class StagedExecution:
    """Virtual deny-only stage grant gate.

    Parent dispatch and current readback are necessary but not sufficient:
    every stage requires a fresh bound approval plus verified stopped/count
    feedback. Waiting is allowed ONLY at a known stopped boundary before any
    new stage, never after an explicit withdrawal/invalid sample or brake.
    """
    def __init__(self, contract, *, fixed=False, boundary_wait=0):
        if type(fixed) is not bool or type(boundary_wait) is not int or not 0<=boundary_wait<=2:
            raise ValueError("configuration")
        self.contract=contract;self.fixed=fixed;self.wait_limit=boundary_wait
        self.latched=False;self.state="idle";self.reason="not_started"
        self.last_frame=-1;self.session=None;self.last_tick=None
        self.seq=-1; self.approval_seq=-1
    def _deny(self,reason):
        self.state="denied";self.latched=True;self.reason=reason;return False
    def start(self,ticket,kind,duration,now,*,parent_accepted,snapshot_verified=False,elevated=False):
        if self.latched or self.state not in ("idle","completed"):return False
        risk=envelope(kind,elevated)
        if risk is None:return self._deny("irreversible_or_unknown_action")
        if (not isinstance(self.contract,Contract) or not self.contract.qualified() or
            self.contract.age!=0 or self.contract.quantum!=1 or
            self.contract.exposure_bound()>risk.transient or
            (kind is ActionKind.INTERRUPTIBLE and self.contract.exposure_bound()>risk.retained) or
            (kind is ActionKind.REVERSIBLE and snapshot_verified is not True)):
            return self._deny("unqualified_declared_envelope")
        if (parent_accepted is not True or type(duration) is not int or not 1<=duration<=100 or
            type(now) is not int or not isinstance(ticket,Dispatch) or
            not isinstance(ticket.session,str) or not ticket.session or
            not isinstance(ticket.nonce,str) or not ticket.nonce or
            any(type(x) is not int for x in (ticket.frame,ticket.issued,ticket.expiry)) or
            ticket.issued!=now or ticket.expiry<=now+duration or ticket.frame<=self.last_frame or
            (self.session is not None and ticket.session!=self.session) or
            (self.last_tick is not None and now<=self.last_tick)):
            return self._deny("invalid_dispatch")
        self.ticket=ticket;self.kind=kind;self.risk=risk;self.duration=duration
        self.session=ticket.session;self.last_frame=ticket.frame;self.last_tick=now-1
        self.stage=-1;self.target=0;self.issued=0;self.waited=0
        # Fixed policy is a comparison of a larger grant cap. All use the
        # same declared action-wide observed-withdrawal exposure bound.
        self.cap=min(risk.transient,risk.retained if kind is ActionKind.INTERRUPTIBLE else risk.transient,
                     8 if self.fixed else risk.segment)
        self.state="running";self.reason="pending_stage";self.brake_at=None;self.restore_at=None
        return True
    def _sample(self,now,sample):
        if sample is None:return Observation.UNKNOWN,True
        if (not isinstance(sample,Readback) or sample.ticket!=self.ticket or
            type(sample.captured) is not int or sample.captured!=now or
            type(sample.sequence) is not int or sample.sequence<=self.seq or
            sample.valid is not True or type(sample.held) is not bool):
            return Observation.UNKNOWN,False
        self.seq=sample.sequence
        return (Observation.RECENT if sample.held else Observation.WITHDRAWN),False
    def _approve(self,now,approval):
        if approval is None:return None
        if (not isinstance(approval,StageApproval) or approval.ticket!=self.ticket or
            type(approval.stage) is not int or approval.stage!=self.stage+1 or
            type(approval.captured) is not int or approval.captured!=now or
            type(approval.sequence) is not int or approval.sequence<=self.approval_seq or
            approval.valid is not True or approval.held is not True):
            return False
        self.approval_seq=approval.sequence
        return True
    def _fb(self,now,f):
        return (isinstance(f,StageFeedback) and f.ticket==self.ticket and
            type(f.now) is int and f.now==now and type(f.stage) is int and f.stage==self.stage and
            type(f.effects) is int and 0<=f.effects<=self.duration and f.valid is True and
            type(f.stopped) is bool and type(f.restored) is bool)
    def _brake(self,now,reason):
        self.latched=True;self.state="braking";self.reason=reason;self.brake_at=now
        return Decision("brake")
    def tick(self,now,*,sample,approval,feedback,parent_revoked=False):
        if self.state in ("idle","completed","denied","halted","rolled_back"):return Decision("none")
        if self.state=="fault":return Decision("brake")
        if type(now) is not int or now!=self.last_tick+1:
            self.latched=True;self.state="fault";self.reason="clock_discontinuity";return Decision("brake")
        self.last_tick=now;fb=self._fb(now,feedback)
        if self.state=="braking":
            # Stop ack alone is insufficient if the independent count disagrees
            # with issued/capped effects. Escrow is never replenished after veto.
            if fb and feedback.stopped and self.issued<=feedback.effects<=self.target:
                if self.kind is ActionKind.REVERSIBLE and feedback.effects>0:
                    self.state="restoring";self.restore_at=now;return Decision("restore")
                self.state="halted";return Decision("none")
            if now-self.brake_at>self.contract.brake:
                self.state="fault";self.reason="brake_unconfirmed"
            return Decision("brake")
        if self.state=="restoring":
            if fb and feedback.stopped and feedback.restored and self.issued<=feedback.effects<=self.target:
                self.state="rolled_back";return Decision("none")
            if not fb or not feedback.stopped or now-self.restore_at>1:
                self.state="fault";self.reason="restore_unconfirmed";return Decision("brake")
            return Decision("none")
        obs,missing=self._sample(now,sample)
        if parent_revoked is not False or obs is Observation.WITHDRAWN or now>=self.ticket.expiry:
            return self._brake(now,"withdrawn_or_expired")
        if not fb or feedback.effects!=self.issued or feedback.restored:
            return self._brake(now,"feedback_unconfirmed")
        boundary=self.issued==self.target
        if boundary and not feedback.stopped:
            return self._brake(now,"stage_stop_unconfirmed")
        if boundary and self.issued==self.duration:
            if obs is not Observation.RECENT:return self._brake(now,"completion_unobserved")
            self.state="completed";self.reason="complete";return Decision("none")
        if not boundary:
            if obs is not Observation.RECENT or approval is not None:
                return self._brake(now,"active_observation_or_unexpected_approval")
            self.issued+=1
            return Decision("advance")
        ok=self._approve(now,approval)
        if obs is Observation.RECENT and ok is True:
            n=min(self.cap,self.duration-self.issued)
            self.stage+=1;self.target=self.issued+n;self.waited=0
            permit=StagePermit(self.ticket,self.stage,now,now+n,n)
            self.issued+=1
            return Decision("advance",permit)
        # This is not fault recovery: only an observed *stopped* boundary and
        # missing (not false, malformed or replayed) evidence may wait.
        if (ok is not False and (obs is Observation.RECENT or missing) and
            self.waited<self.wait_limit):
            self.waited+=1;return Decision("none")
        return self._brake(now,"stage_approval_or_observation_unavailable")
