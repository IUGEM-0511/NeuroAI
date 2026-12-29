"""Research-only revocable virtual-command gate.

EEG is never an authorization source. The independent confirmation method is an
explicit simulation input; this module supplies no authentication, device API,
or guarantee that a human made a genuine choice.
"""
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from secrets import token_hex

class Phase(str, Enum):
    IDLE="idle"
    PROPOSED="proposed"
    AUTHORIZED="authorized"
    CANCELLED="cancelled"
    EXPIRED="expired"
    UNCERTAIN="uncertain"
    EMITTED="emitted"
    STOPPED="stopped"

@dataclass(frozen=True)
class Proposal:
    token: str
    command: str
    created_ms: int
    expires_ms: int
    prediction_confidence: float

@dataclass(frozen=True)
class VirtualOutput:
    token: str
    command: str
    time_ms: int

class RevocableGate:
    """Monotonic-time, one-use, cancel-first state machine, single-thread caller.

    Each frame atomically supplies all events known at the frame time. Stop,
    cancel, invalid input and uncertainty precede confirmation and emission.
    No EEG probability can authorize, and emit produces a dry-run record only.
    A late cancel cannot undo an already emitted virtual record. Hardware
    integration, authenticated confirmation and synchronization are out of scope.
    """
    COMMANDS=frozenset(("left","right","up","select"))
    def __init__(self, *, ttl_ms=2000, grace_ms=300, freshness_ms=250, min_confidence=0.65):
        if any(type(x) is not int or x<=0 for x in (ttl_ms,grace_ms,freshness_ms)) or grace_ms>=ttl_ms:
            raise ValueError("invalid timing policy")
        if isinstance(min_confidence,bool) or not isinstance(min_confidence,(float,int)) or not isfinite(min_confidence) or not 0<=min_confidence<=1:raise ValueError("invalid confidence")
        self.min_confidence=float(min_confidence)
        self.ttl_ms=ttl_ms;self.grace_ms=grace_ms;self.freshness_ms=freshness_ms
        self.phase=Phase.IDLE;self.proposal=None;self.authorized_at=None;self.last_time=-1
        self.last_evidence=None;self.session=token_hex(16);self._counter=0

    def _abort(self, phase):
        self.phase=phase
        self.authorized_at=None
        self.last_evidence=None
        self.proposal=None

    def frame(self, now_ms, *, prediction=None, confidence=None, quality=False,
              confirmation_token=None, cancellation=False, stop=False,
              emit=False):
        """Accept a current prediction and/or independent user confirmation.

        A frame without a valid prediction cannot refresh evidence; when emit
        is requested, stale evidence expires. Explicit cancellation is global
        within this gate, including simultaneous confirm/emit. Tokens and
        confidence never imply user identity. Return VirtualOutput or None.
        """
        if type(now_ms) is not int or now_ms<0 or now_ms<=self.last_time:
            self._abort(Phase.STOPPED)
            raise ValueError("non-monotonic clock")
        self.last_time=now_ms
        if self.phase is Phase.STOPPED:return None
        if stop is True:
            self._abort(Phase.STOPPED);return None
        if cancellation is True:
            self._abort(Phase.CANCELLED);return None
        if any(type(x) is not bool for x in (quality,cancellation,stop,emit)):
            self._abort(Phase.UNCERTAIN);return None
        if quality is not True:
            self._abort(Phase.UNCERTAIN);return None
        if self.proposal is not None and now_ms>=self.proposal.expires_ms:
            self._abort(Phase.EXPIRED)
            # Prevent expired confirmation from converting into another proposal.
            return None
        if self.proposal is not None and (self.last_evidence is None or now_ms-self.last_evidence>self.freshness_ms):
            self._abort(Phase.UNCERTAIN);return None
        if prediction is not None:
            if (not isinstance(prediction,str) or prediction not in self.COMMANDS or
                isinstance(confidence,bool) or not isinstance(confidence,(float,int)) or
                not isfinite(confidence) or not self.min_confidence<=confidence<=1):
                self._abort(Phase.UNCERTAIN);return None
            if self.proposal is not None and prediction!=self.proposal.command:
                self._abort(Phase.UNCERTAIN);return None
            if self.proposal is None:
                # Cannot confirm or emit a proposal that did not exist beforehand.
                if confirmation_token is not None or emit:
                    self._abort(Phase.UNCERTAIN);return None
                self._counter+=1
                self.proposal=Proposal(f"{self.session}:{self._counter}",prediction,now_ms,now_ms+self.ttl_ms,float(confidence))
                self.phase=Phase.PROPOSED
                self.last_evidence=now_ms
                return None
            self.last_evidence=now_ms
        if self.proposal is None:return None
        if self.last_evidence is None or now_ms-self.last_evidence>self.freshness_ms:
            self._abort(Phase.UNCERTAIN);return None
        if confirmation_token is not None:
            if (self.phase is not Phase.PROPOSED or not isinstance(confirmation_token,str) or
                confirmation_token!=self.proposal.token):
                self._abort(Phase.UNCERTAIN);return None
            self.phase=Phase.AUTHORIZED
            self.authorized_at=now_ms
            # Confirmation and emission must be separate frames.
            return None
        if not emit or self.phase is not Phase.AUTHORIZED:return None
        if now_ms-self.authorized_at<self.grace_ms:return None
        record=VirtualOutput(self.proposal.token,self.proposal.command,now_ms)
        self._abort(Phase.EMITTED)
        return record
