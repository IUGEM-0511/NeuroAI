"""Experimental *virtual* authorization diagnostics and final local read gate.

A passing diagnostic establishes only that the modeled readback follows test
stimuli, not that the physical transducer or user agrees. The final sample
must come from a trusted synchronous local adapter; no physical adapter,
clock guarantee, actuator or clinical safety approval is implemented.
"""
from dataclasses import dataclass, replace
import hashlib
import hmac
from .async_authorization import _mac, _valid_tag
from .local_reauthorization import LocalReauthorization

@dataclass(frozen=True)
class Probe:
    session: str
    epoch: int
    command: str
    frame: int
    sensor: int
    nonce: str
    pattern: tuple
    tag: str = ""

    def fields(self):
        return (self.session, self.epoch, self.command, self.frame,
                self.sensor, self.nonce, self.pattern)

@dataclass(frozen=True)
class ProbeReply:
    probe: Probe
    observed: tuple
    tag: str

def _bits(value):
    return (isinstance(value,tuple) and len(value)==10 and
            all(type(x) is int and x in (0,1) for x in value))

def _probe_valid(probe):
    return (isinstance(probe,Probe) and all(isinstance(x,str) and x
            for x in (probe.session,probe.command,probe.nonce)) and
            type(probe.epoch) is int and probe.epoch>0 and
            type(probe.frame) is int and probe.frame>=0 and
            type(probe.sensor) is int and probe.sensor in (0,1) and
            _bits(probe.pattern) and set(probe.pattern)=={0,1} and _valid_tag(probe.tag))

def diagnostic_reply(probe, key, observed):
    """Trusted test adapter signs OBSERVED readback, never inferred consent."""
    if not _probe_valid(probe) or not hmac.compare_digest(
            probe.tag, _mac(key, "v93:probe", *probe.fields())):
        raise ValueError("probe integrity")
    if not _bits(observed):
        raise ValueError("invalid readback")
    return ProbeReply(probe, observed, _mac(key, "v93:readback", *probe.fields(), observed))

@dataclass(frozen=True)
class CommitSample:
    """Local direct call result; NOT a network message or a cached sample."""
    session: str
    epoch: int
    command: str
    frame: int
    nonce: str
    sensor: int
    now: int
    sequence: int
    held: bool
    integrity_ok: bool

class ActiveLocalAuthorization(LocalReauthorization):
    """Experimental active diagnostic and synchronous final read.

    Two unique test keys distinguish signed readback identities in this
    software model; distinct keys alone do not establish hardware independence.
    Health checks are off-actuation test-path observations, never permission.
    The final local reader must obtain actual new measurements atomically in
    the modeled execution event. Calling it is NOT proof of that property.
    """
    def __init__(self, primary_key, health_key, session, local_stop, rearm, *,
                 diagnostic_keys, scope="recovered", final_read=False,
                 diagnostic_budget=40, **kw):
        super().__init__(primary_key, health_key, session, local_stop, rearm, **kw)
        if (not isinstance(diagnostic_keys, tuple) or len(diagnostic_keys)!=2 or
                any(not isinstance(k,bytes) or len(k)<16 for k in diagnostic_keys) or
                len(set((primary_key,health_key)+diagnostic_keys))!=4):
            raise ValueError("separate diagnostic identities")
        if scope not in ("recovered","all") or type(final_read) is not bool:
            raise ValueError("profile")
        if type(diagnostic_budget) is not int or not 0<diagnostic_budget<=self.budget:
            raise ValueError("diagnostic deadline")
        self.diagnostic_keys=diagnostic_keys
        self.scope=scope
        self.final_read=final_read
        self.diagnostic_budget=diagnostic_budget
        self.probes={}
        self.proved=set()
        self.probe_deadline=None
        self.sample_seq=[-1,-1]
        self.last_commit_now=None
        self.diag_reason="not_started"

    def required(self):
        return self.scope=="all" or self.epoch>1

    def _clear_diagnostics(self):
        self.probes.clear()
        self.proved.clear()
        self.probe_deadline=None

    def _stop(self, reason, terminal=False):
        super()._stop(reason,terminal)
        self._clear_diagnostics()

    def tick(self, now):
        # Check the diagnostic deadline BEFORE parent tick clears expired
        # network challenges. Unresolved diagnostic loss is terminal.
        if (type(now) is int and self.probe_deadline is not None and
                now>self.probe_deadline and self.proved!={0,1}):
            self.diag_reason="diagnostic_timeout"
            self._stop(self.diag_reason,True)
        if not super().tick(now):return False
        return not self.terminal

    def _new_nonce(self):
        n=self.nonce_factory()
        if not isinstance(n,str) or len(n)<16 or n in self.nonces:
            self._stop("diagnostic_nonce",True)
            return None
        self.nonces.add(n)
        return n

    def issue(self, now, frame, rearm_now=None):
        remote=super().issue(now,frame,rearm_now=rearm_now)
        self._clear_diagnostics()
        if not remote or not self.required():return remote
        self.probe_deadline=now+self.diagnostic_budget
        for i,key in enumerate(self.diagnostic_keys):
            n=self._new_nonce()
            if n is None:return ()
            # Nonce-derived challenge with both low and high; response
            # identity is additionally nonce/frame bound by the MAC.
            # Test-path unpredictability depends on nonce and adapter quality.
            digest=hashlib.sha256(n.encode()).digest()
            pattern=(0,1)+tuple((digest[0]>>i)&1 for i in range(8))
            if digest[1]&1:pattern=tuple(reversed(pattern))
            p=Probe(self.session,self.epoch,self.command,frame,i,n,pattern)
            self.probes[i]=replace(p,tag=_mac(key,"v93:probe",*p.fields()))
        self.diag_reason="pending"
        return remote

    def observe_diagnostics(self, now, replies):
        if not self.tick(now):return
        try:replies=tuple(replies)
        except (TypeError,ValueError):
            self._stop("diagnostic_format",True);return
        for r in replies:
            if not isinstance(r,ProbeReply) or not _probe_valid(r.probe) or not _bits(r.observed):
                self._stop("diagnostic_format",True);return
            p=r.probe;i=p.sensor;k=self.diagnostic_keys[i]
            if (not _valid_tag(r.tag) or not _valid_tag(p.tag) or not hmac.compare_digest(p.tag,_mac(k,"v93:probe",*p.fields())) or
                not hmac.compare_digest(r.tag,_mac(k,"v93:readback",*p.fields(),r.observed))):
                self._stop("diagnostic_integrity",True);return
            if p.session!=self.session or p.epoch<self.epoch or p.frame<self.frame:
                continue  # authentic but old, never refreshes
            if p!=self.probes.get(i) or self.probe_deadline is None or now>self.probe_deadline:
                self._stop("diagnostic_binding",True);return
            if r.observed!=p.pattern or any(type(x) is not int for x in r.observed):
                self.diag_reason="diagnostic_readback_mismatch"
                self._stop(self.diag_reason,True);return
            self.proved.add(i)
        if self.proved=={0,1}:self.diag_reason="verified_test_path"

    def _commit(self,now,frame,reader,receiver_clock):
        if (not callable(reader) or not callable(receiver_clock) or
                (self.last_commit_now is not None and now<=self.last_commit_now)):
            self._stop("commit_unavailable",True);return False
        nonce=self._new_nonce()
        if nonce is None:return False
        self.last_commit_now=now
        try:
            # A separate receiver-clock callback must confirm the read
            # completed in the same modeled tick. It is not a hard real-time
            # guarantee; a live device would need a physical output interlock.
            start=receiver_clock()
            if type(start) is not int or start!=now:
                self._stop("commit_clock_changed",True);return False
            samples=tuple(reader(self.session,self.epoch,self.command,frame,nonce,now))
            finish=receiver_clock()
            if type(finish) is not int or finish!=now:
                self._stop("commit_clock_changed",True);return False
        except Exception:
            self._stop("commit_reader_failure",True);return False
        if len(samples)!=2 or any(not isinstance(s,CommitSample) for s in samples):
            self._stop("commit_missing_sample",True);return False
        seen=set()
        for s in samples:
            if (type(s.sensor) is not int or s.sensor not in (0,1) or s.sensor in seen or
                    (s.session,s.epoch,s.command,s.frame,s.nonce,s.now)!=(self.session,self.epoch,self.command,frame,nonce,now) or
                    type(s.epoch) is not int or type(s.frame) is not int or type(s.now) is not int or
                    type(s.sequence) is not int or s.sequence<=self.sample_seq[s.sensor] or
                    s.held is not True or s.integrity_ok is not True):
                self._stop("commit_release_or_uncertain",True);return False
            seen.add(s.sensor)
        for s in samples:self.sample_seq[s.sensor]=s.sequence
        return True

    def virtual_frame(self,now,frame,local_now,*,predicted,quality_ok,revision_clear,
                      rearm_now=None,reader=None,receiver_clock=None):
        if not self.tick(now) or self.state not in ("proposed","authorized"):return False
        # Revocation and local stop have precedence; no tests can override them.
        if not self.local.allows(local_now) or revision_clear is not True:
            self._stop("local_stop_or_revision",True);return False
        check=self.required() and bool(self.pending) and frame==self.frame
        if check and (self.proved!={0,1} or self.probe_deadline is None or now>self.probe_deadline):
            self.diag_reason="diagnostic_unproven"
            self._stop(self.diag_reason,True);return False
        # Test path must not override a missing remote approval. The direct
        # read occurs only after both remote replies and test proof.
        if check and self.final_read and len(self.received)==2 and not self._commit(now,frame,reader,receiver_clock):
            return False
        out=super().virtual_frame(now,frame,local_now,predicted=predicted,quality_ok=quality_ok,
                                   revision_clear=revision_clear,rearm_now=rearm_now)
        if check:self._clear_diagnostics()
        return out
