"""Virtual-only dual-path revoke and explicitly confirmed recovery.

Distinct HMAC keys model separate authenticated paths; no hardware, identity,
realtime scheduling or actual network security is claimed.
"""
from .authorization_transport import AuthorizationMonitor, Witness, signed

RECOVERABLE=frozenset(("expiry","gap_or_reorder","stale"))

class DualAuthorization:
    def __init__(self, primary_key, revoke_key, *, lease_ms=150, max_age_ms=50):
        if primary_key==revoke_key:raise ValueError("independent integrity fixtures")
        self.gate=AuthorizationMonitor(primary_key,lease_ms=lease_ms,max_age_ms=max_age_ms)
        self._safety=AuthorizationMonitor(revoke_key)
        self.history={}
        self.proposal_at=None
        self.veto=False

    @property
    def state(self):return self.gate.state
    @property
    def reason(self):return self.gate.reason
    @property
    def epoch(self):return self.gate.epoch

    def _latch(self,reason):
        self.veto=True;self.gate._stop(reason)

    def begin(self,now,command):
        # Initial call only. Explicit release is terminal for this virtual
        # session, not a communication failure that can be retried.
        if self.history or self.veto:raise ValueError("initial proposal only")
        return self._begin(now,command)

    def _begin(self,now,command):
        epoch=self.gate.begin(now,command)
        self.history[epoch]=command;self.proposal_at=now
        return epoch

    def recover(self,now,command):
        if not self.gate.tick(now) or self.veto or self.state!="stopped" or self.reason not in RECOVERABLE:
            raise ValueError("not a recoverable communication fault")
        if self.history.get(self.epoch)!=command:raise ValueError("same command required")
        # Proposal confers no authorization; an independently signed later
        # confirmation must arrive in the fresh epoch.
        return self._begin(now,command)

    def receive(self,now,primary=(),safety=()):
        """One receiver transaction; authentic revocation on either path wins.
        Any signed old-epoch revoke within the same session is conservative
        terminal veto, even after a communication recovery proposal.
        """
        if not self.gate.tick(now):
            self._latch("clock");return
        p,q=list(primary),list(safety)
        if any(not self.gate._valid(m) for m in p) or any(not self._safety._valid(m) or m.kind!="revoke" for m in q):
            self._latch("integrity");return
        revokes=[m for m in p+q if m.kind=="revoke"]
        for m in revokes:
            if m.epoch not in self.history or self.history[m.epoch]!=m.command or m.issued_ms>now:
                self._latch("revoke_binding");return
        if revokes:
            self._latch("revoked");return
        if self.veto:return
        active=[m for m in p if m.epoch==self.epoch]
        if any(m.kind=="confirm" and m.issued_ms<self.proposal_at for m in active):
            self._latch("preproposal_confirmation");return
        self.gate.receive(now,active)
        if self.state=="stopped" and self.reason not in RECOVERABLE:
            self.veto=True

    def virtual_frame(self,now,**kwargs):
        if self.veto:return False
        emitted=self.gate.virtual_frame(now,**kwargs)
        if self.state=="stopped" and self.reason not in RECOVERABLE:self.veto=True
        return emitted
