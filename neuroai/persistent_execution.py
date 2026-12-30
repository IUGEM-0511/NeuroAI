"""Offline-only write-ahead cumulative quota journal.

Two ordinary copies and an independently retained anchor are modeled. Real
file tests exercise fsync and restart, not independent physical storage.
Neither hashes nor filesystem locks establish consent or resist coordinated
rollback of all trusted storage. No automatic new-session or reset API.
"""
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import os
from pathlib import Path
from .minimal_execution import charge, ActionPlan, ExtraWitness
from .staged_execution import StageEscrow, StagePermit

@dataclass(frozen=True)
class State:
    session: str
    maximum: int = 32
    reserved: int = 0
    count: int = 0
    last: int = -1
    actions: int = 0
    nonce: str = ""
    units: int = 0
    used: int = 0
    multiplier: int = 0
    expiry: int = -1
    witness: int = -1
    sealed: bool = False

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def entry(previous, state):
    body={"sequence":len(previous),"previous":previous[-1]["digest"] if previous else "",
          "state":asdict(state)}
    return dict(body,digest=hashlib.sha256(canonical(body)).hexdigest())

def validate(log,session):
    if not log:raise ValueError("missing history")
    old=None
    for i,r in enumerate(log):
        s=State(**r["state"])
        if r!=entry(log[:i],s):raise ValueError("broken chain")
        if (s.session!=session or s.maximum!=32 or
            any(type(getattr(s,k)) is not int for k in ("maximum","reserved","count","last","actions","units","used","multiplier","expiry","witness"))
            or type(s.sealed) is not bool or not isinstance(s.nonce,str) or not 0<=s.count<=s.reserved<=s.maximum
            or not 0<=s.used<=s.units<=16 or s.actions<0 or s.last< -1
            or (bool(s.nonce)!=(s.units>0)) or (s.nonce and s.multiplier not in (1,2))
            or (not s.nonce and (s.used or s.multiplier or s.expiry!=-1))):
            raise ValueError("invalid state")
        if old is None:
            if s!=State(session):raise ValueError("not genesis")
        elif (s.reserved<old.reserved or s.count<old.count or s.last<old.last or s.actions<old.actions
              or s.witness<old.witness or (old.sealed and not s.sealed)):
            raise ValueError("nonmonotonic history")
        old=s
    return old

class MemoryJournal:
    """Synthetic append-only fault-injection backend. Copy 2 is the anchor.
    A live controller caches validated prefixes; only complete log omissions,
    stale snapshots and malformed tails are injected. File backend revalidates
    full chains every read. Neither handles arbitrary coordinated forgery.
    """
    def __init__(self, session):
        self.logs=[[entry([],State(session))] for _ in range(3)]
        self.skip=set()
    def read(self,i):return self.logs[i]
    def append(self,i,r):
        if i not in self.skip:self.logs[i].append(r)

class FileJournal:
    """Three explicitly provisioned paths; single-writer advisory lock.
    Existing files never opened with O_CREAT. Partial append fails closed.
    Separate paths on one disk do not constitute hardware independence.
    """
    def __init__(self,paths):
        import fcntl
        self.paths=tuple(Path(p) for p in paths)
        if len(self.paths)!=3 or len({p.resolve() for p in self.paths})!=3:
            raise ValueError("three distinct paths required")
        self.lock=self.paths[2].with_suffix(self.paths[2].suffix+".lock")
        self.fd=os.open(self.lock,os.O_RDWR|os.O_NOFOLLOW)
        try:fcntl.flock(self.fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:os.close(self.fd);raise
    @classmethod
    def provision(cls,paths,session):
        """Explicit offline research genesis only; refuses ANY existing path.
        Provisioning authority is outside the controller; never call on boot.
        """
        paths=tuple(Path(p) for p in paths)
        if not isinstance(session,str) or not session or len(paths)!=3 or len({p.resolve() for p in paths})!=3:
            raise ValueError("invalid provisioning")
        lock=paths[2].with_suffix(paths[2].suffix+".lock")
        if any(p.exists() or p.is_symlink() for p in (*paths,lock)):raise FileExistsError("existing history")
        for p in (*paths,lock):
            fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,"wb") as f:
                if p!=lock:f.write(canonical(entry([],State(session)))+b"\n")
                f.flush();os.fsync(f.fileno())
            d=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(d)
            finally:os.close(d)
    def read(self,i):
        fd=os.open(self.paths[i],os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,"rb") as f:raw=f.read()
        if not raw.endswith(b"\n"):raise ValueError("torn log")
        return [json.loads(r) for r in raw.splitlines()]
    def append(self,i,r):
        fd=os.open(self.paths[i],os.O_WRONLY|os.O_APPEND|os.O_NOFOLLOW)
        with os.fdopen(fd,"ab") as f:
            f.write(canonical(r)+b"\n");f.flush();os.fsync(f.fileno())
    def close(self):os.close(self.fd)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

class PersistentQuota:
    """Reserve and charge BEFORE the virtual effect. No credit/refund.
    Interrupted or ambiguous active actions cannot resume after restart.
    Failed commit denies; no rollback/repair of a disagreement is attempted.
    """
    def __init__(self,store,session,*,padded=False,require_extra=False):
        self.store=store;self.session=session;self.padded=padded;self.require_extra=require_extra
        self.latched=False;self.reason="ready";self.state=State(session);self.head=None
        if self.agree():
            if self.state.nonce or self.state.sealed:self.close("active_or_sealed_restart")
    def close(self,reason):
        # Try to persist denial even on a coherent log. If storage failed,
        # divergence itself remains deny-only on restart.
        if not self.latched:
            try:
                logs=[self.store.read(i) for i in range(3)]
                if logs[0]==logs[1]==logs[2]:
                    s=validate(logs[0],self.session)
                    if not s.sealed:
                        r=entry(logs[0],replace(s,sealed=True))
                        for i in (2,0,1):self.store.append(i,r)
            except (OSError,ValueError,TypeError,KeyError,IndexError):pass
        self.latched=True;self.reason=reason
    def agree(self):
        if self.latched:return False
        try:
            logs=[self.store.read(i) for i in range(3)]
            if not logs[0]==logs[1]==logs[2]:raise ValueError("journal disagreement")
            if isinstance(self.store,MemoryJournal) and self.head is not None and logs[0] and logs[0][-1]["digest"]==self.head:
                s=self.state
                if logs[0][-1]!=entry(logs[0][:-1],s):raise ValueError("invalid cached head")
            else:s=validate(logs[0],self.session)
            # A live process also rejects rollback even when every copy agrees.
            if self.head is not None and logs[0][-1]["digest"]!=self.head:raise ValueError("head changed")
            self.state=s;self.head=logs[0][-1]["digest"]
            if s.sealed:raise ValueError("sealed")
            return True
        except (OSError,ValueError,TypeError,KeyError,IndexError):
            self.close("missing_corrupt_stale_or_sealed");return False
    def commit(self,s):
        if not self.agree():return False
        try:
            r=entry(self.store.read(0),s)
            # If any append fails, a reservation or charge is NOT available
            # for effect; partial durable commit cannot be silently recovered.
            for i in (2,0,1):self.store.append(i,r)
            self.head=r["digest"]
            if isinstance(self.store,MemoryJournal):
                if any(not self.store.read(i) or self.store.read(i)[-1]!=r for i in range(3)):
                    self.close("incomplete_write_ahead_commit");return False
                self.state=s
            return self.agree()
        except (OSError,ValueError,TypeError,KeyError,IndexError):
            self.close("append_failed");return False
    def start(self,plan,*,witness=None):
        if not self.agree():return False
        c=charge(plan,self.padded)
        s=self.state
        if c is None or s.nonce or plan.ticket.session!=self.session or plan.ticket.frame<=s.last or s.reserved+c[0]>s.maximum:
            self.close("invalid_replay_or_exhausted");return False
        w=s.witness
        if self.require_extra and s.actions>=2:
            if (not isinstance(witness,ExtraWitness) or witness.plan!=plan or type(witness.captured) is not int
                or witness.captured!=plan.ticket.issued or type(witness.sequence) is not int or witness.sequence<=w
                or witness.requested is not True or witness.valid is not True or witness.independent is not True):
                self.close("extra_witness_unverified");return False
            w=witness.sequence
        return self.commit(replace(s,reserved=s.reserved+c[0],last=plan.ticket.frame,actions=s.actions+1,
                                   nonce=plan.ticket.nonce,units=plan.units,used=0,multiplier=c[1],
                                   expiry=plan.ticket.expiry,witness=w))
    def can_effect(self,ticket):
        if not self.agree():return False
        s=self.state
        return (s.nonce and ticket.session==s.session and ticket.nonce==s.nonce and ticket.frame==s.last
                and ticket.issued==s.last and ticket.expiry==s.expiry and s.used<s.units and s.count+s.multiplier<=s.reserved)
    def record(self,ticket):
        if not self.can_effect(ticket):return False
        s=self.state
        return self.commit(replace(s,count=s.count+s.multiplier,used=s.used+1))
    def finish(self,ticket,stopped,completed,effects):
        if not self.agree():return False
        s=self.state
        if (not s.nonce or ticket.session!=s.session or ticket.nonce!=s.nonce or ticket.frame!=s.last
            or ticket.issued!=s.last or ticket.expiry!=s.expiry or type(effects) is not int
            or effects!=s.used or effects!=s.units or stopped is not True or completed is not True):
            self.close("incomplete_or_count_unconfirmed");return False
        return self.commit(replace(s,nonce="",units=0,used=0,multiplier=0,expiry=-1))

class PersistentPlant(StageEscrow):
    """Virtual escrow with write-ahead accounting, never a device adapter."""
    def __init__(self,plan,quota,*,witness=None,bypass=False,tick_fault=None):
        super().__init__(plan.ticket);self.quota=quota;self.bypass=bypass;self.tick_fault=tick_fault
        self.admitted=self.bypass or quota.start(plan,witness=witness)
    def accept(self,permit,now):
        if not self.admitted:return False
        if not self.bypass and (not self.quota.can_effect(self.ticket) or not isinstance(permit,StagePermit)
             or type(permit.units) is not int or permit.units>self.quota.state.units-self.quota.state.used):return False
        return super().accept(permit,now)
    def effect(self,now):
        if self.tick_fault:self.tick_fault(now)
        if not self.admitted:self.halt();return False
        if self.bypass:return super().effect(now)
        if (type(now) is not int or self.expiry is None or self.remaining<=0 or not self.issued<=now<self.expiry
            or (self.last_effect is not None and now<=self.last_effect)):
            return super().effect(now)
        if not self.quota.record(self.ticket):
            self.halt();return False
        ok=super().effect(now)
        if not ok:self.quota.close("ambiguous_effect")
        return ok
    def allow_extra_effect(self,now):return self.bypass or self.quota.record(self.ticket)
    def finalize(self,*,actual_stopped,state,effects):
        if self.admitted and not self.bypass:self.quota.finish(self.ticket,actual_stopped,state=="completed",effects)
