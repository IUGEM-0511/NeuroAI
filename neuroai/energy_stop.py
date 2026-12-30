"""Virtual finite-resource and stop-reservation research, NOT actuator control.

Dimensionless energy is an additional independent modeled resource.
Energy alone cannot bound travel (e.g. an external load can move freely).
Independent travel, effort, exposure and effect-count limits remain necessary.
No claims about a real energy source, mechanics, latency or independent host.
"""
from dataclasses import dataclass
from .execution_isolation import Dispatch
from .vector_impact import Impact,STEP,LIMIT,ZERO,bound,valid_step

ENERGY_LIMIT=80
LOW=Impact(1,1,1,1)

def times(v,n):
    if not isinstance(v,Impact) or not v.valid() or type(n) is not int or n<0:raise ValueError("nonnegative vector")
    return Impact(*(x*n for x in v.values()))

def work(v):
    """Stipulated work tariff (NOT joules or a real mechanical law)."""
    if not isinstance(v,Impact) or not v.valid():raise ValueError("impact")
    return v.travel+v.effort

def difference(a,b):
    if not b.le(a):raise ValueError("negative impact")
    return Impact(*(x-y for x,y in zip(a.values(),b.values())))

@dataclass(frozen=True)
class Mode:
    ceiling: Impact
    stop_steps: int
    verified: bool
    def valid(self):
        return valid_step(self.ceiling) and type(self.stop_steps) is int and 1<=self.stop_steps<=2 and self.verified is True

@dataclass(frozen=True)
class Reservation:
    ticket:Dispatch
    tick:int
    ceiling:Impact
    role:str

class EnergyEscrow:
    """Retained finite store with nonfungible vector limit and brake escrow.

    Reserve a ticket's complete worst-case stopping cost before its first
    drive. Unused stop allocation is forfeited, never transferred to drive
    or another ticket. Brake spending stays available after drive is closed.
    New ticket never reuses previous stopping reserve; replay is denied.
    """
    def __init__(self,session,energy_limit=ENERGY_LIMIT):
        if not isinstance(session,str) or not session:raise ValueError("session")
        if type(energy_limit) is not int or not 1<=energy_limit<=ENERGY_LIMIT:raise ValueError("energy limit")
        self.session=session;self._energy_limit=energy_limit;self._committed=ZERO;self._drive=ZERO;self._brake=ZERO
        self._energy=0;self._ticket=None;self._mode=None;self._stop_left=0
        self._last=-1;self._closed=False;self._pending=None;self._seen=set();self.reason="ready"
    @property
    def committed(self):return self._committed
    @property
    def drive(self):return self._drive
    @property
    def brake(self):return self._brake
    @property
    def energy(self):return self._energy
    @property
    def stop_left(self):return self._stop_left
    @property
    def closed(self):return self._closed
    def close_drive(self,reason):
        self.reason=reason;self._closed=True
    def _charge(self,v):
        if not self._committed.add(v).le(LIMIT) or self._energy+work(v)>self._energy_limit:return False
        self._committed=self._committed.add(v);self._energy+=work(v);return True
    def drive_pulse(self,ticket,tick,mode):
        if self.closed or self._pending is not None or not bound(ticket,self.session,tick,self._last) or not isinstance(mode,Mode) or not mode.valid():
            self.close_drive("invalid_drive");return None
        if not isinstance(ticket.nonce,str) or not ticket.nonce or type(ticket.frame) is not int:
            self.close_drive("invalid_ticket_identity");return None
        new=ticket!=self._ticket
        if (new and ticket in self._seen) or (not new and mode!=self._mode):
            self.close_drive("ticket_replay_or_mode_change");return None
        if new and self._ticket is not None:
            self.close_drive("previous_stop_unconfirmed");return None
        stop=times(mode.ceiling,mode.stop_steps) if new else ZERO
        if not self._charge(stop.add(mode.ceiling)):
            self.close_drive("insufficient_drive_and_stop");return None
        if new:
            self._ticket=ticket;self._mode=mode;self._stop_left=mode.stop_steps;self._seen.add(ticket)
        self._drive=self._drive.add(mode.ceiling);self._last=tick
        self._pending=Reservation(ticket,tick,mode.ceiling,"drive");return self._pending
    def brake_pulse(self,ticket,tick):
        # Revocation closes drive but never spends/destroys brake allocation.
        self.close_drive("braking")
        if (self._pending is not None or ticket!=self._ticket or self._mode is None or
            type(tick) is not int or tick<=self._last or self._stop_left<=0):return None
        c=self._mode.ceiling;self._stop_left-=1;self._brake=self._brake.add(c);self._last=tick
        self._pending=Reservation(ticket,tick,c,"brake");return self._pending
    def confirm_rest(self,ticket,verified):
        # Only the independent simulated mechanical rest path may call this.
        # No refund or reopening of closed drive, even with true rest.
        if not isinstance(ticket,Dispatch) or ticket!=self._ticket or verified is not True or self._pending is not None:
            self.close_drive("rest_unconfirmed");return False
        self._stop_left=0;self._ticket=None;self._mode=None;return True
    def consume(self,pulse):
        if pulse is None or pulse is not self._pending:
            self.close_drive("invalid_receipt");return False
        self._pending=None;return True

def virtual_drive(demand,ceiling,*,coupled=True):
    """Before delivery, stipulated intrinsic drive saturation.

    If coupling fails, raw demand is emitted; no post-result clipping.
    External force is not an argument to this drive law.
    """
    if not valid_step(ceiling) or not isinstance(demand,Impact) or not demand.valid() or demand.effects!=1 or not all(x>0 for x in demand.values()):
        raise ValueError("invalid drive")
    return Impact(*(min(a,b) for a,b in zip(demand.values(),ceiling.values()))) if coupled else demand
