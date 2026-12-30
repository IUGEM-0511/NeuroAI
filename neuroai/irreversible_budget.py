"""Research-only virtual independent history root and irreversible effect fuse.

Each root is an in-memory stand-in for an independently retained physical
trust domain. There is no hardware, driver, socket, provisioning on boot,
or reset/refund method. Replacing or rolling back these objects is possible
in Python and is explicitly tested as a common-mode counterexample. No
neural classifier or successful prediction conveys authorization.
"""
from dataclasses import asdict
import hashlib
from .persistent_execution import State, canonical, entry, PersistentQuota
from .staged_execution import StageEscrow, StagePermit
from .execution_isolation import Dispatch

class HistoryRoot:
    """Independent commitment to the last acknowledged authorization record.
    Created once at explicit simulation genesis, not by the controller.
    """
    def __init__(self,session):
        if not isinstance(session,str) or not session:raise ValueError("session")
        self._session=session;self._state=State(session)
        self._head=entry([],self._state)["digest"];self._sequence=0
        self._sealed=False;self._fuse_spent=0;self._pending=False
    @property
    def sealed(self):return self._sealed
    @property
    def head(self):return self._head
    @property
    def state(self):return self._state
    def seal(self):self._sealed=True
    def matches(self,state,head):
        return not self._sealed and state==self._state and head==self._head
    def matches_fuse(self,fuse):
        return not self._sealed and not self._pending and fuse is not None and not fuse.sealed and fuse.session==self._session and fuse.spent==self._fuse_spent
    def acknowledge_burn(self,fuse):
        if self._sealed or not self._pending or fuse is None or fuse.sealed or fuse.session!=self._session or fuse.spent!=self._fuse_spent+1:
            self.seal();return False
        self._fuse_spent+=1;self._pending=False
        return True
    def advance(self,old_head,record,state):
        """Check a single extension, never replace a record or rewind."""
        if self._sealed or self._pending:self.seal();return False
        previous=self._state
        try:
            body={"sequence":self._sequence+1,"previous":self._head,"state":asdict(state)}
            expected=dict(body,digest=hashlib.sha256(canonical(body)).hexdigest())
            valid=(old_head==self._head and record==expected
                and state.session==self._session and state.maximum==32
                and previous.reserved<=state.reserved<=state.maximum
                and previous.count<=state.count<=state.reserved and state.last>=previous.last
                and state.witness>=previous.witness and not state.sealed)
            # Permit only reserve, single effect charge, or completed finish.
            p=previous;s=state
            reserve=(not p.nonce and bool(s.nonce) and s.actions==p.actions+1
                     and s.reserved>p.reserved and s.count==p.count and s.last>p.last
                     and s.used==0 and 1<=s.units<=16 and s.multiplier in (1,2)
                     and s.reserved-p.reserved>=s.units*s.multiplier and s.expiry>s.last)
            stable=(s.last==p.last and s.actions==p.actions and s.reserved==p.reserved and s.witness==p.witness)
            burn=(stable and bool(p.nonce) and s.nonce==p.nonce and s.units==p.units
                  and s.multiplier==p.multiplier and s.expiry==p.expiry and s.used==p.used+1
                  and s.used<=s.units and s.count==p.count+p.multiplier)
            finish=(stable and bool(p.nonce) and not s.nonce and p.used==p.units
                    and s.count==p.count and s.units==s.used==s.multiplier==0 and s.expiry==-1)
            if not valid or not (reserve or burn or finish):raise ValueError("non-extension")
        except (TypeError,ValueError,KeyError,AttributeError):
            self.seal();return False
        self._state=state;self._head=expected["digest"];self._sequence+=1;self._pending=burn
        return True

class EffectFuse:
    """Independent lifetime effect slots, consumed BEFORE simulated effects.
    No credit, no renewal, no dependence on session files or software count.
    Session binding and monotone effect tick reject replay. This is an abstract
    fuse, not a physically irreversible counter implemented by Python.
    """
    LIMIT=32
    def __init__(self,session):
        if not isinstance(session,str) or not session:raise ValueError("session")
        self._session=session;self._spent=0;self._last=-1;self._sealed=False
    @property
    def session(self):return self._session
    @property
    def spent(self):return self._spent
    @property
    def remaining(self):return self.LIMIT-self._spent
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True
    def burn(self,ticket,now):
        if self._sealed:return False
        if (not isinstance(ticket,Dispatch) or ticket.session!=self._session or type(now) is not int
                or now<ticket.issued or now<=self._last or self._spent>=self.LIMIT):
            self.seal();return False
        self._spent+=1;self._last=now
        return True

class RootedQuota:
    """Three existing journals plus independent history commitment.
    Any incomplete commit, mismatch, active restart or absent root burns the
    denial latch at both surviving trust roots. No recovery/reconciliation
    API. A software-only bypass is a distinct fault, not a recovery path.
    """
    def __init__(self,store,session,history,fuse,*,padded=False,require_extra=False):
        self.history=history;self.fuse=fuse
        self.q=PersistentQuota(store,session,padded=padded,require_extra=require_extra)
        self.latched=False;self.reason="ready"
        self.check()
    @property
    def state(self):return self.q.state
    def close(self,reason):
        self.latched=True;self.reason=reason
        if self.history is not None:self.history.seal()
        if self.fuse is not None:self.fuse.seal()
        self.q.close(reason)
        return False
    def check(self):
        if self.latched:return False
        if (self.history is None or self.fuse is None or self.fuse.sealed or
                not self.q.agree() or not self.history.matches(self.q.state,self.q.head) or not self.history.matches_fuse(self.fuse)):
            return self.close("independent_history_unavailable_or_mismatched")
        return True
    def _change(self,fn,*args,**kwargs):
        if not self.check():return False
        old=self.q.head
        if not fn(*args,**kwargs):return self.close(self.q.reason)
        try:
            record=self.q.store.read(0)[-1]
            if self.history.advance(old,record,self.q.state) and self.history.matches(self.q.state,self.q.head):
                return True
        except (OSError,ValueError,KeyError,TypeError,IndexError):pass
        return self.close("history_commit_unconfirmed")
    def start(self,plan,*,witness=None):return self._change(self.q.start,plan,witness=witness)
    def can_effect(self,ticket):return self.check() and self.q.can_effect(ticket)
    def record(self,ticket):return self._change(self.q.record,ticket)
    def acknowledge_burn(self):
        if self.history is not None and self.history.acknowledge_burn(self.fuse):return True
        return self.close("effect_fuse_receipt_missing")
    def finish(self,ticket,stopped,completed,effects):return self._change(self.q.finish,ticket,stopped,completed,effects)

class FusedPlant(StageEscrow):
    """Virtual effect gate evaluated at every actual or coast effect.
    Bypass flags exist SOLELY for explicit adversarial simulation.
    """
    def __init__(self,plan,quota,fuse,*,witness=None,bypass_software=False,bypass_fuse=False,tick_fault=None):
        super().__init__(plan.ticket);self.quota=quota;self.fuse=fuse
        self.bypass_software=bypass_software;self.bypass_fuse=bypass_fuse;self.tick_fault=tick_fault
        self.admitted=(bypass_software or quota.start(plan,witness=witness))
    def accept(self,permit,now):
        if not self.admitted or (not self.bypass_fuse and (self.fuse is None or self.fuse.sealed or self.fuse.remaining<=0)):
            return False
        if not self.bypass_software and (not self.quota.can_effect(self.ticket) or not isinstance(permit,StagePermit)
                or type(permit.units) is not int or permit.units>self.quota.state.units-self.quota.state.used):
            return False
        return super().accept(permit,now)
    def _burn(self,now):
        if self.bypass_fuse:return True
        if self.fuse is not None and self.fuse.burn(self.ticket,now):
            return self.bypass_software or self.quota.acknowledge_burn()
        if not self.bypass_software:self.quota.close("independent_effect_limit_or_fault")
        return False
    def effect(self,now):
        if self.tick_fault:self.tick_fault(now)
        if not self.admitted:self.halt();return False
        # Don't charge an invalid/duplicate/no-effect call.
        if (type(now) is not int or self.expiry is None or self.remaining<=0 or
                not self.issued<=now<self.expiry or (self.last_effect is not None and now<=self.last_effect)):
            return super().effect(now)
        if not self.bypass_software and not self.quota.record(self.ticket):self.halt();return False
        if not self._burn(now):self.halt();return False
        ok=super().effect(now)
        if not ok and not self.bypass_software:self.quota.close("ambiguous_effect")
        return ok
    def allow_extra_effect(self,now):
        # A simulated coast path can defeat stage escrow, but not the separate
        # fuse unless the explicitly injected fuse-bypass fault is active.
        if not self.bypass_software and not self.quota.record(self.ticket):return False
        return self._burn(now)
    def finalize(self,*,actual_stopped,state,effects):
        if self.admitted and not self.bypass_software:self.quota.finish(self.ticket,actual_stopped,state=="completed",effects)
