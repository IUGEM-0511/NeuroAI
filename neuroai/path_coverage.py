"""Virtual execution veto, not a hardware interlock or proof of physical independence."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ObservationPath:
    name: str
    domains: tuple[str, ...]
    exercised: tuple[str, ...]
    known: bool = True

@dataclass(frozen=True)
class Coverage:
    qualified: bool
    uncovered: tuple[str, ...]
    shared: tuple[str, ...]

def assess(paths):
    """A declared topology screen. Readback coverage is not inferred from keys."""
    paths = tuple(paths)
    if len(paths) != 3 or any(not isinstance(p, ObservationPath) for p in paths):
        return Coverage(False, ("manifest",), ())
    if any(not isinstance(p.name,str) or not p.name for p in paths) or len({p.name for p in paths}) != 3:
        return Coverage(False, ("identity",), ())
    missing, shared, seen = [], set(), set()
    for p in paths:
        if (p.known is not True or not isinstance(p.domains,tuple) or
            not isinstance(p.exercised,tuple) or not p.domains or
            any(not isinstance(d,str) or not d for d in p.domains+p.exercised) or
            len(set(p.domains)) != len(p.domains) or not set(p.exercised)<=set(p.domains)):
            missing.append(p.name+":unknown")
            continue
        missing.extend(p.name+":"+d for d in p.domains if d not in p.exercised)
        shared.update(seen.intersection(p.domains))
        seen.update(p.domains)
    return Coverage(not missing and not shared,tuple(sorted(missing)),tuple(sorted(shared)))

@dataclass(frozen=True)
class Ticket:
    session: str
    epoch: int
    frame: int
    nonce: str
    emit: int
    deadline: int

@dataclass(frozen=True)
class VetoSample:
    ticket: Ticket
    now: int
    sequence: int
    held: bool
    valid: bool

class BoundaryVeto:
    """Deny-only, one-use staging. Inputs are virtual trusted adapter contracts."""
    def __init__(self, paths):
        self.coverage = assess(paths)
        self.pending = None
        self.last_sequence = -1
        self.last_frame = -1
        self.reason = "not_started"
        self.latched = False

    def stop(self, reason):
        self.pending = None
        self.latched = True
        self.reason = reason
        return False

    def stage(self, ticket, *, parent_accepted, test_ok):
        if self.latched:return False
        if (not self.coverage.qualified or test_ok is not True or
            parent_accepted is not True or self.pending is not None or
            not isinstance(ticket,Ticket) or not ticket.session or not ticket.nonce or
            any(type(v) is not int for v in (ticket.epoch,ticket.frame,ticket.emit,ticket.deadline)) or
            ticket.epoch<1 or ticket.frame<=self.last_frame or ticket.emit>=ticket.deadline):
            return self.stop("unqualified_or_invalid_stage")
        self.pending=ticket
        self.last_frame=ticket.frame
        return True

    def release(self, now, sample, *, session, epoch, still_authorized, test_ok):
        t=self.pending
        self.pending=None  # one use, even when rejected
        if self.latched:return False
        if (t is None or type(now) is not int or now!=t.emit or now>=t.deadline or
            (session,epoch)!=(t.session,t.epoch) or still_authorized is not True or
            test_ok is not True or not self.coverage.qualified or not isinstance(sample,VetoSample) or
            sample.ticket!=t or type(sample.now) is not int or sample.now!=now or
            type(sample.sequence) is not int or sample.sequence<=self.last_sequence or
            sample.held is not True or sample.valid is not True):
            return self.stop("execution_veto_or_uncertainty")
        self.last_sequence=sample.sequence
        self.reason="virtual_release"
        return True
