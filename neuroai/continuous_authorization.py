"""Research-only continuous explicit authorization lease. No hardware or authentication."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from secrets import token_hex
from .revision_guard import RevisionEvidence
from .revocable_intent import Phase,Proposal,VirtualOutput,RevocableGate

@dataclass(frozen=True)
class Witness:
    """Independent simulated user-held signal. Never constructed from EEG."""
    token:str
    sequence:int
    time_ms:int
    active:bool

class ContinuousAuthorizationGate:
    """Monotonic, deny-only lease around a command-specific grant.

    Every output is virtual and separately requested. Exact next sequence
    and current frame timestamp are required for renewal. Revocation, signal
    loss, changed prediction, expiry and invalid packets kill the entire grant.
    A caller must actually deliver frames and independent verified user inputs;
    absence of frames does not implement a physical watchdog.
    """
    def __init__(self,*,lease_ms=250,ttl_ms=10000,grace_ms=100,spacing_ms=50,min_confidence=.65,require_current_witness=True):
        if any(type(v) is not int or v<=0 for v in (lease_ms,ttl_ms,grace_ms,spacing_ms)) or lease_ms>=ttl_ms or grace_ms>=ttl_ms:raise ValueError("timing policy")
        if type(min_confidence) not in (int,float) or not isfinite(min_confidence) or not 0<=min_confidence<=1:raise ValueError("confidence")
        self.lease_ms,self.ttl_ms,self.grace_ms,self.spacing_ms=lease_ms,ttl_ms,grace_ms,spacing_ms
        if type(require_current_witness) is not bool:raise ValueError("witness policy")
        self.require_current_witness=require_current_witness
        self.min_confidence=min_confidence
        self.last_time=-1;self.session=token_hex(16);self.counter=0
        self._reset(Phase.IDLE)

    def _reset(self,phase):
        self.phase=phase;self.proposal=None;self.confirmed=None;self.deadline=None;self.sequence=None;self.last_output=None

    def frame(self,now_ms,*,prediction=None,confidence=None,quality=False,revision=RevisionEvidence.UNCERTAIN,witness=None,cancel=False,stop=False,emit=False):
        if type(now_ms) is not int or now_ms<0 or now_ms<=self.last_time:
            self._reset(Phase.STOPPED);raise ValueError("monotonic clock")
        self.last_time=now_ms
        if self.phase is Phase.STOPPED:return None
        if stop is True:self._reset(Phase.STOPPED);return None
        if cancel is True:self._reset(Phase.CANCELLED);return None
        if any(type(x) is not bool for x in (quality,cancel,stop,emit)):
            self._reset(Phase.UNCERTAIN);return None
        if witness is not None:
            valid=(type(witness) is Witness and self.proposal is not None and type(witness.token) is str and witness.token==self.proposal.token and
                type(witness.sequence) is int and witness.sequence==(0 if self.sequence is None else self.sequence+1) and
                type(witness.time_ms) is int and witness.time_ms==now_ms and type(witness.active) is bool)
            if not valid:self._reset(Phase.UNCERTAIN);return None
            if witness.active is False:self._reset(Phase.CANCELLED);return None
        if self.proposal is not None and (now_ms>=self.proposal.expires_ms or (self.deadline is not None and now_ms>=self.deadline)):
            self._reset(Phase.EXPIRED);return None
        if quality is not True or revision is not RevisionEvidence.CLEAR or type(prediction) is not str or prediction not in RevocableGate.COMMANDS or type(confidence) not in (int,float) or not isfinite(confidence) or not self.min_confidence<=confidence<=1:
            self._reset(Phase.UNCERTAIN);return None
        if self.proposal is None:
            if witness is not None or emit:self._reset(Phase.UNCERTAIN);return None
            self.counter+=1
            self.proposal=Proposal(f"{self.session}:{self.counter}",prediction,now_ms,now_ms+self.ttl_ms,float(confidence))
            self.phase=Phase.PROPOSED
            return None
        if prediction!=self.proposal.command:self._reset(Phase.UNCERTAIN);return None
        if witness is not None:
            self.sequence=witness.sequence;self.deadline=min(now_ms+self.lease_ms,self.proposal.expires_ms)
            if self.phase is Phase.PROPOSED:
                self.phase=Phase.AUTHORIZED;self.confirmed=now_ms
                return None # confirmation and emission must be distinct frames
        if not emit or self.phase is not Phase.AUTHORIZED:return None
        # Default: a fresh explicit witness is required at each virtual output.
        if self.require_current_witness and witness is None:return None
        if now_ms-self.confirmed<self.grace_ms or (self.last_output is not None and now_ms-self.last_output<self.spacing_ms):return None
        self.last_output=now_ms
        return VirtualOutput(self.proposal.token,self.proposal.command,now_ms)
