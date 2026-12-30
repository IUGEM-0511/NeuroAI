"""Offline two-origin impact envelope. Not an actuator or hardware guarantee.

Intervals are externally supplied prospective bounds, not brain predictions;
a post-effect observation cannot undo an effect. Python shares a host and is
not a security boundary. A terminal request can only deny an existing action.
"""
from dataclasses import dataclass
from .vector_impact import Impact,ZERO,STEP,LIMIT,bound,valid_step
from .execution_isolation import Dispatch

def join(a,b):return Impact(*(max(x,y) for x,y in zip(a.values(),b.values())))
def meet(a,b):return Impact(*(min(x,y) for x,y in zip(a.values(),b.values())))
def subtract(a,b):return Impact(*(max(0,x-y) for x,y in zip(a.values(),b.values())))

@dataclass(frozen=True)
class Interval:
    low:Impact
    high:Impact
    def valid(self):
        return isinstance(self.low,Impact) and isinstance(self.high,Impact) and self.low.le(self.high)
    def overlaps(self,other):
        return isinstance(other,Interval) and self.valid() and other.valid() and join(self.low,other.low).le(meet(self.high,other.high))

def exact(v):return Interval(v,v)

@dataclass(frozen=True)
class Origin:
    name:str
    domains:frozenset
    def valid(self):
        return isinstance(self.name,str) and bool(self.name) and isinstance(self.domains,frozenset) and bool(self.domains) and all(isinstance(x,str) and x for x in self.domains)

@dataclass(frozen=True)
class Prospect:
    ticket:Dispatch
    tick:int
    origin:str
    before:Interval
    step:Interval

@dataclass(frozen=True)
class Readback:
    ticket:Dispatch
    tick:int
    origin:str
    after:Interval

@dataclass(frozen=True)
class Hold:
    prospect:Prospect
    cost:Impact
    cumulative:Impact

class IndependentPath:
    """A separately modeled pre-effect retained, irreversible debit."""
    def __init__(self,session,origin):
        if not isinstance(session,str) or not session or not isinstance(origin,Origin) or not origin.valid():raise ValueError("origin/session")
        self.session=session;self.origin=origin;self._used=ZERO;self._seen=exact(ZERO);self._last=-1;self._pending=None;self._sealed=False
    @property
    def used(self):return self._used
    @property
    def seen(self):return self._seen
    @property
    def sealed(self):return self._sealed
    def seal(self):self._sealed=True;self._pending=None
    def eligible(self,p,ticket,tick):
        return (not self.sealed and self._pending is None and bound(ticket,self.session,tick,self._last)
            and isinstance(p,Prospect) and p.ticket==ticket and type(p.tick) is int and p.tick==tick and p.origin==self.origin.name
            and isinstance(p.before,Interval) and p.before.valid() and isinstance(p.step,Interval) and p.step.valid()
            and p.before.overlaps(self.seen) and p.before.low.le(self.used)
            and valid_step(p.step.low) and valid_step(p.step.high))
    def reserve(self,p,ticket,tick,cost):
        if not self.eligible(p,ticket,tick) or not valid_step(cost) or not p.step.high.le(cost) or not self.used.add(cost).le(LIMIT):
            self.seal();return None
        self._used=self.used.add(cost);self._last=tick;self._pending=Hold(p,cost,self.used);return self._pending
    def verify(self,h,reading):
        if (self.sealed or h is None or h is not self._pending or not isinstance(reading,Readback)
            or reading.ticket!=h.prospect.ticket or type(reading.tick) is not int or reading.tick!=h.prospect.tick
            or reading.origin!=self.origin.name or not isinstance(reading.after,Interval) or not reading.after.valid()):
            self.seal();return False
        after=reading.after;before=h.prospect.before
        # Intersect declared step interval with independently observed delta.
        delta=Interval(subtract(after.low,before.high),subtract(after.high,before.low))
        if (not before.low.le(after.high) or not after.low.le(self.used)
            or not delta.overlaps(h.prospect.step) or not delta.low.le(h.cost)):
            self.seal();return False
        # Keep only values that are compatible with all irreversible bounds.
        low=join(self.seen.low,after.low)
        high=meet(after.high,self.used)
        if not low.le(high):self.seal();return False
        self._seen=Interval(low,high);self._pending=None;return True

class TerminalEnvelope:
    """Two independently stipulated sources and retained paths, fail closed.

    Domains are deployment declarations, not proof of physical independence.
    No refund/reset/reprovision API, no new authorization, no actuator API.
    """
    def __init__(self,a,b,*,typed=False):
        if not isinstance(a,IndependentPath) or not isinstance(b,IndependentPath) or type(typed) is not bool:raise ValueError("configuration")
        self.a=a;self.b=b;self.typed=typed;self.reason="ready";self._sealed=False
        if a.session!=b.session or a.origin.name==b.origin.name or a.origin.domains&b.origin.domains:self.close("declared_shared_origin")
    @property
    def sealed(self):return self._sealed or self.a.sealed or self.b.sealed
    def close(self,reason):
        self.reason=reason;self._sealed=True;self.a.seal();self.b.seal();return False
    def execute(self,ticket,tick,p,q,deliver,read_a,read_b):
        if self.sealed:return False
        if (self.a.used!=self.b.used or not self.a.seen.overlaps(self.b.seen)
            or not self.a.eligible(p,ticket,tick) or not self.b.eligible(q,ticket,tick)):
            return self.close("missing_invalid_or_rolled_back_origin")
        if not p.before.overlaps(q.before) or not p.step.overlaps(q.step):
            return self.close("independent_origin_disagreement")
        # Never intersect upper costs to gain permission. A union bound costs
        # at least as much as either valid origin. Fixed uses the whole step.
        cost=join(p.step.high,q.step.high) if self.typed else STEP
        h=self.a.reserve(p,ticket,tick,cost);k=self.b.reserve(q,ticket,tick,cost)
        if h is None or k is None:return self.close("retained_terminal_limit")
        try:
            if deliver() is not True:return self.close("uncertain_effect")
        except Exception:return self.close("uncertain_effect")
        try:
            x=read_a();y=read_b()
            good_a=self.a.verify(h,x);good_b=self.b.verify(k,y)
            if not good_a or not good_b or not x.after.overlaps(y.after):self.close("independent_post_effect_disagreement")
        except Exception:self.close("independent_post_effect_unavailable")
        # Already delivered: never erase from outcome when postcheck fails.
        return True

class TerminalPort:
    __slots__=("_request",)
    def __init__(self,request):self._request=request
    def request(self,ticket,tick):return self._request(ticket,tick)

def bind_terminal(envelope,ticket,*,prospect_a,prospect_b,deliver,read_a,read_b):
    def request(t,tick):
        if t!=ticket or type(tick) is not int:return envelope.close("request_binding_mismatch")
        try:p=prospect_a(tick);q=prospect_b(tick)
        except Exception:return envelope.close("prospect_unavailable")
        return envelope.execute(t,tick,p,q,lambda:deliver(tick),lambda:read_a(tick),lambda:read_b(tick))
    return TerminalPort(request)
