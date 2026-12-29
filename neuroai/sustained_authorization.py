"""Research-only virtual authorization: independent health and fresh session epochs.

No real-time clock, network, physical control or human identity is implemented.
An authenticated heartbeat is path health, never consent.
"""
from dataclasses import dataclass,replace
import json,hmac,hashlib

@dataclass(frozen=True)
class Packet:
    session:str
    epoch:int
    command:str
    sequence:int
    issued_ms:int
    kind:str
    tag:str=""
    def payload(self):
        return json.dumps(["NeuroAI-v90",self.session,self.epoch,self.command,self.sequence,self.issued_ms,self.kind],separators=(",",":")).encode()

def sign(key,session,epoch,command,sequence,issued_ms,kind):
    p=Packet(session,epoch,command,sequence,issued_ms,kind)
    return replace(p,tag=hmac.new(key,p.payload(),hashlib.sha256).hexdigest())

RECOVERABLE=frozenset(("expiry","gap_or_reorder","stale","health_expired","health_missing"))

class SustainedAuthorization:
    def __init__(self,primary_key,safety_key,session,*,lease_ms=150,max_age_ms=50,health_age_ms=25,recovery_frame_age_ms=None):
        if any(not isinstance(k,bytes) or len(k)<16 for k in (primary_key,safety_key)) or primary_key==safety_key:raise ValueError("distinct test keys")
        if not isinstance(session,str) or len(session)<16:raise ValueError("fresh session identifier")
        if any(type(x) is not int or x<=0 for x in (lease_ms,max_age_ms,health_age_ms)) or max(max_age_ms,health_age_ms)>lease_ms:raise ValueError("time budget")
        self._primary=primary_key;self._safety=safety_key;self.session=session
        if recovery_frame_age_ms is not None and (type(recovery_frame_age_ms) is not int or not 0<=recovery_frame_age_ms<=max_age_ms):raise ValueError("recovery frame age")
        self.lease_ms=lease_ms;self.max_age_ms=max_age_ms;self.health_age_ms=health_age_ms;self.recovery_frame_age_ms=recovery_frame_age_ms
        self.epoch=0;self.command=None;self.history={};self.now=-1;self.state="idle";self.reason="idle";self.veto=False
        self.proposal_at=-1;self.deadline=None;self.pending=False;self.sequence=-1;self.issued=-1
        self.health_sequence=-1;self.health_issued=-1;self.health_deadline=None;self.confirmed_at=None
        self.stop_at=None
    def _stop(self,reason,terminal=False):
        if self.veto:return
        self.state="stopped";self.reason=reason;self.pending=False;self.deadline=None
        self.health_deadline=None;self.stop_at=self.now
        self.veto=terminal
    def tick(self,now):
        if type(now) is not int or now<0 or now<self.now:
            self._stop("clock",True);return False
        self.now=now
        if self.veto:return False
        if self.state in ("proposed","authorized") and now>=self.deadline:self._stop("expiry")
        if self.state=="authorized":
            if self.health_deadline is not None and now>=self.health_deadline:self._stop("health_expired")
            elif self.health_deadline is None and now>=self.confirmed_at+self.health_age_ms:self._stop("health_missing")
        if self.pending and now-self.issued>self.max_age_ms:self.pending=False
        return True
    def _proposal(self,now,command):
        self.epoch+=1;self.command=command;self.history[self.epoch]=command
        self.proposal_at=now;self.deadline=now+self.lease_ms;self.pending=False
        self.sequence=-1;self.issued=-1;self.health_sequence=-1;self.health_issued=-1;self.health_deadline=None
        self.confirmed_at=None;self.state="proposed";self.reason="proposal"
        return self.epoch
    def begin(self,now,command):
        if not self.tick(now) or self.history or self.state!="idle" or not isinstance(command,str) or not command or len(command)>128:raise ValueError("initial fresh proposal required")
        return self._proposal(now,command)
    def recover(self,now,command):
        if not self.tick(now) or self.veto or self.state!="stopped" or self.reason not in RECOVERABLE or command!=self.command:raise ValueError("not recoverable")
        return self._proposal(now,command)
    def _valid(self,m,key,kinds):
        if not isinstance(m,Packet) or not isinstance(m.kind,str) or m.kind not in kinds:return False
        if any(type(v) is not int or v<0 for v in (m.epoch,m.sequence,m.issued_ms)):return False
        if any(not isinstance(v,str) for v in (m.session,m.command,m.tag)):return False
        try:return hmac.compare_digest(m.tag,hmac.new(key,m.payload(),hashlib.sha256).hexdigest())
        except (TypeError,ValueError,UnicodeError):return False
    def receive(self,now,primary=(),safety=()):
        # Even a stopped (recoverable) epoch processes a late genuine revoke.
        if not self.tick(now):return
        p,q=list(primary),list(safety)
        if any(not self._valid(m,self._primary,("confirm","renew","revoke")) for m in p) or any(not self._valid(m,self._safety,("health","revoke")) for m in q):
            self._stop("integrity",True);return
        # A valid packet from an unrelated session cannot authorize/veto the
        # current explicit session. Unrecognized current-session epoch fails closed.
        p=[m for m in p if m.session==self.session];q=[m for m in q if m.session==self.session]
        if any(m.epoch not in self.history or self.history[m.epoch]!=m.command or m.issued_ms>now for m in p+q):
            self._stop("binding_or_clock",True);return
        if any(m.kind=="revoke" for m in p+q):
            self._stop("revoked",True);return
        if self.state not in ("proposed","authorized"):return
        p=[m for m in p if m.epoch==self.epoch];q=[m for m in q if m.epoch==self.epoch]
        # Health tolerates missing sequence IDs (it never grants or renews
        # primary credit). Older or duplicate health can never extend expiry.
        for m in q:
            if m.issued_ms<self.proposal_at:
                self._stop("preproposal_health",True);return
            if m.sequence<=self.health_sequence:continue
            if m.issued_ms<=self.health_issued:
                self._stop("health_clock",True);return
            if now-m.issued_ms>=self.health_age_ms:continue
            self.health_sequence=m.sequence;self.health_issued=m.issued_ms
            self.health_deadline=m.issued_ms+self.health_age_ms
        for m in p:
            if m.sequence<=self.sequence:continue
            if m.issued_ms<self.proposal_at:
                self._stop("preproposal_authorization",True);return
            if m.sequence!=self.sequence+1 or m.issued_ms<=self.issued:
                self._stop("gap_or_reorder");return
            if (m.kind=="confirm")!=(self.state=="proposed"):
                self._stop("bad_transition",True);return
            if now-m.issued_ms>self.max_age_ms:
                self._stop("stale");return
            if self.state=="proposed":self.confirmed_at=now
            self.sequence=m.sequence;self.issued=m.issued_ms;self.pending=True
            self.deadline=m.issued_ms+self.lease_ms
            self.state="authorized";self.reason="authorized"
        # Receive does not create output. An expired already-observed health
        # stream is never refreshed by an old packet or by main confirmation.
        if self.state=="authorized" and self.health_deadline is not None and now>=self.health_deadline:self._stop("health_expired")
    def virtual_frame(self,now,*,predicted,quality_ok,revision_clear):
        if not self.tick(now) or self.state!="authorized":return False
        if revision_clear is not True:
            self._stop("revision_uncertain",True);return False
        if predicted!=self.command or quality_ok is not True:
            self.pending=False;return False
        if not self.pending:return False
        # Consume primary authorization at this attempted frame, even when
        # link health is absent; a later health packet cannot release it.
        self.pending=False
        # Optional stricter research profile only for re-confirmed epochs;
        # an in-flight old credit cannot execute on a later output tick.
        if self.epoch>1 and self.recovery_frame_age_ms is not None and now-self.issued>self.recovery_frame_age_ms:return False
        return self.health_deadline is not None and now<self.health_deadline
