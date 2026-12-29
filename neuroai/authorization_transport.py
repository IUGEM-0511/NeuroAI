"""Virtual research-only authorization transport; never an actuator interface.

A synthetic monotonic clock is shared by sender and receiver. HMAC is a test
fixture for message integrity, not a deployment protocol or identity proof.
Each accepted confirmation/heartbeat can authorize at most one virtual frame.
"""
from dataclasses import dataclass, replace
import hashlib
import hmac
import json

@dataclass(frozen=True)
class Witness:
    epoch: int
    command: str
    sequence: int
    issued_ms: int
    kind: str
    tag: str = ""

    def payload(self):
        return json.dumps([self.epoch, self.command, self.sequence,
                           self.issued_ms, self.kind], separators=(",", ":")).encode()

def signed(key: bytes, epoch: int, command: str, sequence: int,
           issued_ms: int, kind: str) -> Witness:
    msg = Witness(epoch, command, sequence, issued_ms, kind)
    return replace(msg, tag=hmac.new(key, msg.payload(), hashlib.sha256).hexdigest())

class AuthorizationMonitor:
    """Fail closed on expiry, gaps, invalid messages and clock rollback.

    Receiver watchdog must be scheduled independently of model frames; this
    class offers a deterministic tick, not a realtime scheduler. No heartbeat,
    including an authenticated one, proves a person's internal mental state.
    """
    def __init__(self, key: bytes, *, lease_ms=150, max_age_ms=50, single_use=True):
        if not isinstance(key, bytes) or len(key)<16:
            raise ValueError("test key must be at least 16 bytes")
        if any(type(v) is not int or v<=0 for v in (lease_ms,max_age_ms)) or max_age_ms>lease_ms:
            raise ValueError("invalid time budget")
        self._key=key
        self.lease_ms=lease_ms
        self.max_age_ms=max_age_ms
        self.single_use=single_use
        self.epoch=0
        self.now=-1
        self.command=None
        self.state="idle"
        self.reason="idle"
        self.deadline=None
        self.sequence=-1
        self.issued=-1
        self.pending=False

    def _stop(self, reason):
        self.state="stopped"
        self.reason=reason
        self.pending=False
        self.deadline=None

    def tick(self, now):
        if type(now) is not int or now<0 or now<self.now:
            self._stop("clock")
            return False
        self.now=now
        if self.state in ("proposed","authorized") and now>=self.deadline:
            self._stop("expiry")
        if self.single_use and self.pending and now-self.issued>self.max_age_ms:
            self.pending=False
        return True

    def begin(self, now, command):
        if not self.tick(now) or self.state in ("proposed","authorized"):
            raise ValueError("invalid proposal")
        if not isinstance(command,str) or not command or len(command)>128:
            raise ValueError("invalid command")
        self.epoch+=1
        self.command=command
        self.state="proposed"
        self.reason="proposal"
        self.deadline=now+self.lease_ms
        self.sequence=-1
        self.issued=-1
        self.pending=False
        return self.epoch

    def _valid(self, msg):
        if not isinstance(msg,Witness):
            return False
        if any(type(v) is not int or v<0 for v in (msg.epoch,msg.sequence,msg.issued_ms)):
            return False
        if not isinstance(msg.command,str) or not isinstance(msg.kind,str) or not isinstance(msg.tag,str):
            return False
        if msg.kind not in ("confirm","renew","revoke"):
            return False
        try:
            return hmac.compare_digest(msg.tag,hmac.new(self._key,msg.payload(),hashlib.sha256).hexdigest())
        except (TypeError,ValueError,UnicodeError):
            return False

    def receive(self, now, messages):
        """Process same-tick deliveries as one transaction; revoke wins."""
        if not self.tick(now):
            return
        if self.state not in ("proposed","authorized"):
            return
        packets=list(messages)
        if any(not self._valid(m) for m in packets):
            self._stop("integrity")
            return
        current=[m for m in packets if m.epoch==self.epoch]
        if any(m.command!=self.command or m.issued_ms>now for m in current):
            self._stop("binding_or_clock")
            return
        # A late authenticated revoke in the current epoch is still a veto.
        if any(m.kind=="revoke" for m in current):
            self._stop("revoked")
            return
        for m in current:  # arrival order, never sort away reordering
            if m.sequence<=self.sequence:
                continue  # replay cannot renew lease or restore credit
            if m.sequence!=self.sequence+1 or m.issued_ms<=self.issued:
                self._stop("gap_or_reorder")
                return
            if (m.kind=="confirm")!=(self.state=="proposed"):
                self._stop("bad_transition")
                return
            if now-m.issued_ms>self.max_age_ms:
                self._stop("stale")
                return
            self.sequence=m.sequence
            self.issued=m.issued_ms
            self.deadline=(m.issued_ms if self.single_use else now)+self.lease_ms
            self.pending=True
            self.state="authorized"
            self.reason="authorized"

    def virtual_frame(self, now, *, predicted, quality_ok, revision_clear):
        if not self.tick(now) or self.state!="authorized":
            return False
        if quality_ok is not True or revision_clear is not True or predicted!=self.command:
            # A model may deny output but cannot create or renew authorization.
            self.pending=False
            if revision_clear is not True:
                self._stop("revision_uncertain")
            return False
        if self.single_use and not self.pending:
            return False
        self.pending=False
        return True
