"""Offline virtual action governor. Never a physical actuator or authorization grant.

All domains, propagation, brake and feedback bounds are DECLARED model
assumptions. Passing them cannot establish hardware truth or human consent.
"""
from dataclasses import dataclass
from enum import Enum
from .path_coverage import ObservationPath, assess

class ActionKind(str, Enum):
    REVERSIBLE = "reversible_virtual"
    INTERRUPTIBLE = "interruptible_partial_effect"
    IRREVERSIBLE = "irreversible"

class Observation(str, Enum):
    RECENT = "observed_recent_hold_not_proof"
    WITHDRAWN = "observed_withdrawal"
    UNKNOWN = "unobservable"

@dataclass(frozen=True)
class Contract:
    paths: tuple[ObservationPath,...]
    propagation: int  # max modeled user-to-readback latency (ticks)
    age: int          # max local sample age
    brake: int        # max modeled residual physical ticks
    quantum: int = 1

    def qualified(self):
        return (isinstance(self.paths,tuple) and assess(self.paths).qualified and
                all(type(v) is int and 0<=v<=100 for v in (self.propagation,self.age,self.brake)) and
                type(self.quantum) is int and self.quantum>0)

    def exposure_bound(self):
        if not self.qualified():return None
        # Include polling discretization, last tolerated sample, and brake.
        return (self.propagation+self.age+1+self.brake)*self.quantum

@dataclass(frozen=True)
class Action:
    kind: ActionKind
    duration: int
    transient_budget: int
    snapshot_verified: bool=False

@dataclass(frozen=True)
class Dispatch:
    session: str
    frame: int
    nonce: str
    issued: int
    expiry: int

@dataclass(frozen=True)
class Readback:
    ticket: Dispatch
    captured: int
    sequence: int
    held: bool
    valid: bool

@dataclass(frozen=True)
class Feedback:
    ticket: Dispatch
    now: int
    stopped: bool
    restored: bool
    valid: bool

class ExecutionIsolation:
    """Single-action, terminal-on-veto virtual governor with separate feedback.

    A dispatch comes from existing explicit parent authorization. Readback is
    deny-only. An unknown or false observation latches; further commands cannot
    restart it. A snapshot only describes reversible *virtual* state.
    """
    def __init__(self, contract, *, rollback=True):
        self.contract=contract
        self.rollback=rollback is True
        self.ticket=None
        self.action=None
        self.state="idle"
        self.reason="not_started"
        self.last_frame=-1
        self.session=None
        self.last_sequence=-1
        self.last_tick=None
        self.latest=None
        self.steps=0
        self.brake_at=None
        self.restore_at=None
        self.observation=Observation.UNKNOWN
        self.latched=False

    def _deny(self, reason):
        self.latched=True
        self.reason=reason
        self.state="denied"
        return False

    def start(self, ticket, action, now, *, parent_accepted):
        if self.latched or self.state not in ("idle","completed"):return False
        if not isinstance(action,Action) or not isinstance(action.kind,ActionKind):
            return self._deny("invalid_action")
        if action.kind is ActionKind.IRREVERSIBLE:
            # Never authorize irreversible action through this research gate.
            self.reason="irreversible_denied"
            return False
        if not isinstance(self.contract,Contract) or not self.contract.qualified():
            return self._deny("observation_path_unqualified")
        if (type(action.duration) is not int or not 1<=action.duration<=100 or
            type(action.transient_budget) is not int or action.transient_budget<self.contract.exposure_bound() or
            (action.kind is ActionKind.REVERSIBLE and action.snapshot_verified is not True)):
            return self._deny("unbounded_action_or_snapshot")
        if (parent_accepted is not True or not isinstance(ticket,Dispatch) or type(now) is not int or
            not isinstance(ticket.session,str) or not ticket.session or
            not isinstance(ticket.nonce,str) or not ticket.nonce or
            any(type(x) is not int for x in (ticket.frame,ticket.issued,ticket.expiry)) or
            ticket.frame<=self.last_frame or ticket.issued!=now or
            ticket.expiry<=now+action.duration or
            (self.session is not None and ticket.session!=self.session) or
            (self.last_tick is not None and now<=self.last_tick)):
            return self._deny("invalid_or_stale_dispatch")
        self.ticket=ticket;self.action=action;self.session=ticket.session;self.last_frame=ticket.frame
        self.state="running";self.reason="pending_first_observation"
        self.latest=None;self.steps=0;self.brake_at=None;self.restore_at=None
        self.last_tick=now-1;self.observation=Observation.UNKNOWN
        return True

    def _observe(self, now, sample):
        if sample is not None:
            if (not isinstance(sample,Readback) or sample.ticket!=self.ticket or
                type(sample.captured) is not int or type(sample.sequence) is not int or
                sample.sequence<=self.last_sequence or sample.captured<self.ticket.issued or not 0<=now-sample.captured<=self.contract.age or
                sample.valid is not True or type(sample.held) is not bool or
                (self.latest is not None and sample.captured<=self.latest.captured)):
                return Observation.UNKNOWN
            self.latest=sample
            self.last_sequence=sample.sequence
        if self.latest is None or not 0<=now-self.latest.captured<=self.contract.age:
            return Observation.UNKNOWN
        return Observation.RECENT if self.latest.held else Observation.WITHDRAWN

    def _feedback_valid(self, now, feedback):
        return (isinstance(feedback,Feedback) and feedback.ticket==self.ticket and
                type(feedback.now) is int and feedback.now==now and feedback.valid is True and
                type(feedback.stopped) is bool and type(feedback.restored) is bool)

    def _brake(self, now, reason):
        self.latched=True;self.state="braking";self.reason=reason;self.brake_at=now
        return "brake"

    def tick(self, now, *, sample, feedback, parent_revoked=False):
        """Output is a virtual command: advance/brake/restore/none."""
        if self.state in ("idle","denied","completed","halted","rolled_back"):return "none"
        if self.state=="fault":return "brake"
        if type(now) is not int or self.last_tick is None or now!=self.last_tick+1:
            self.latched=True;self.state="fault";self.reason="clock_discontinuity";return "brake"
        self.last_tick=now
        fb=self._feedback_valid(now,feedback)
        if self.state=="braking":
            if fb and feedback.stopped:
                if self.rollback and self.action.kind is ActionKind.REVERSIBLE and self.steps>0:
                    self.state="restoring";self.restore_at=now
                    return "restore"
                self.state="halted"
                return "none"
            if now-self.brake_at>self.contract.brake:
                self.state="fault";self.reason="brake_unconfirmed"
            return "brake"
        if self.state=="restoring":
            if fb and feedback.stopped and feedback.restored:
                self.state="rolled_back"
                return "none"
            if not fb or not feedback.stopped or now-self.restore_at>1:
                self.state="fault";self.reason="restoration_unconfirmed"
                return "brake"
            return "none"
        self.observation=self._observe(now,sample)
        # Even after the final advance, do not declare completion unless the
        # plant has stopped and the final authorization observation is valid.
        if (parent_revoked is not False or self.observation is not Observation.RECENT or
            not fb or now>=self.ticket.expiry):
            return self._brake(now,"withdrawn" if self.observation is Observation.WITHDRAWN or parent_revoked is not False else "unobservable_or_expired")
        if self.steps==self.action.duration:
            if feedback.stopped:
                self.state="completed";self.reason="complete"
                return "none"
            return self._brake(now,"completion_unconfirmed")
        self.steps+=1
        return "advance"
