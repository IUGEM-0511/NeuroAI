"""Opt-in v10.7 offline integration, not a device driver or safety certification.

Reuses existing continuous authorization, local envelope and stop escrow.
Only emits immutable simulated trace records; no external emitter, callbacks,
network or hardware. A one-action session seals drive permanently on any
withdrawal or uncertainty. Brake expenditure is stop-only and pre-reserved,
not another movement authorization. Real stopping is not established.
"""
from dataclasses import dataclass
from enum import Enum
from .continuous_authorization import ContinuousAuthorizationGate, Witness
from .revision_guard import RevisionEvidence
from .revocable_intent import Phase
from .execution_isolation import Dispatch
from .vector_impact import Impact,STEP,ZERO,LIMIT
from .worst_case_envelope import Rating,LocalHold,RetainedRail,LocalStage,WorstCaseEnvelope
from .energy_stop import Mode,EnergyEscrow
from .research_architecture import EvidenceFrame

class ExecutionState(str,Enum):
    WAITING="waiting"
    DRIVING="virtual_driving"
    STOPPING="virtual_stopping"
    VIRTUAL_REST="virtual_rest_confirmed"
    STOP_UNCONFIRMED="stop_unconfirmed"
    SEALED_NO_MOTION="sealed_no_motion"

@dataclass(frozen=True)
class SimulationConditions:
    """Stipulated fault flags; not diagnostics or detected hardware health."""
    brake_effective:bool=True
    rest_observable:bool=True
    def __post_init__(self):
        if type(self.brake_effective) is not bool or type(self.rest_observable) is not bool:
            raise ValueError("boolean simulation conditions")

@dataclass(frozen=True)
class FrameResult:
    tick:int
    state:ExecutionState
    authority_phase:str
    proposal_token:str|None
    reason:str
    drive_pulse:bool
    brake_pulse:bool
    virtual_motion_level:int|None
    reserved:Impact
    drive_impact:Impact
    brake_impact:Impact
    total_impact:Impact
    outer_drive_debit:Impact
    stop_reserve_remaining:int
    operational_admission:bool=False

class IntegratedResearchSession:
    """Single-thread, externally stepped virtual experiment. No background watchdog.

    A current compatible neural candidate and independent Witness are inputs
    to the existing gate; neither alone suffices. Each active pulse requires
    a fresh output from the gate. A missing pulse (including a non-drive
    frame), expiry, stream/revision fault or revoke seals drive. Stop advances
    on subsequent increasing ticks without further positive authorization.
    No public reset and no hardware callback. A new instance is a separate
    simulation, *not* safe reprovisioning of a real-world budget.
    """
    def __init__(self,*,research_consent=False,conditions=SimulationConditions()):
        if research_consent is not True:raise PermissionError("explicit offline research consent required")
        if type(conditions) is not SimulationConditions:raise ValueError("simulation conditions")
        self._conditions=conditions
        self._auth=ContinuousAuthorizationGate()
        s=self._auth.session
        self._outer=WorstCaseEnvelope(RetainedRail(s),LocalStage(s,1))
        self._escrow=EnergyEscrow(s)
        self._mode=Mode(STEP,2,True)
        self._ticket=None;self._rating=None;self._last=-1
        self._evidence_sequence=-1;self._evidence_source=None
        self._drive=ZERO;self._brake=ZERO
        self._level=0;self._state=ExecutionState.WAITING
        self._sealed=False;self._reason="awaiting_candidate"
    def _seal(self,reason):
        if self._sealed:return
        self._sealed=True;self._reason=reason
        self._outer.close("integrated_drive_closed")
        self._escrow.close_drive("integrated_drive_closed")
        self._state=ExecutionState.STOPPING if self._drive!=ZERO else ExecutionState.SEALED_NO_MOTION
    def _snapshot(self,tick,drive=False,brake=False):
        total=self._drive.add(self._brake)
        if not total.le(self._escrow.committed) or not self._escrow.committed.le(LIMIT):
            raise AssertionError("virtual impact accounting invariant")
        p=self._auth.proposal
        return FrameResult(tick,self._state,"sealed" if self._sealed else self._auth.phase.value,
            None if self._sealed or p is None else p.token,self._reason,drive,brake,
            self._level if self._conditions.rest_observable else None,
            self._escrow.committed,self._drive,self._brake,total,self._outer.rail.used,self._escrow.stop_left)
    def _stop_step(self,tick):
        if self._state is not ExecutionState.STOPPING:return self._snapshot(tick)
        if self._ticket is None:
            self._state=ExecutionState.STOP_UNCONFIRMED;return self._snapshot(tick)
        # No ordinary material/authorization request here. This is the
        # separate *already prepaid* stop-only receipt; it cannot emit drive.
        # Each pulse counts against actual simulated impact even if ineffective.
        spent=False
        if self._level>0:
            receipt=self._escrow.brake_pulse(self._ticket,tick)
            if receipt is None or receipt.role!="brake" or not self._escrow.consume(receipt):
                self._state=ExecutionState.STOP_UNCONFIRMED
                return self._snapshot(tick)
            self._brake=self._brake.add(receipt.ceiling);spent=True
            if self._conditions.brake_effective:self._level-=1
        if self._level==0:
            if self._conditions.rest_observable and self._escrow.confirm_rest(self._ticket,True):
                self._state=ExecutionState.VIRTUAL_REST
            else:self._state=ExecutionState.STOP_UNCONFIRMED
        elif self._escrow.stop_left==0:self._state=ExecutionState.STOP_UNCONFIRMED
        return self._snapshot(tick,brake=spent)

    def frame(self,now_ms,*,evidence=None,revision=RevisionEvidence.UNCERTAIN,
              witness=None,request_drive=False,cancel=False,stop=False):
        """Process one monotonically increasing logical frame.

        Stop/revoke precede consent, prediction and drive. Malformed clock
        seals drive but does not spend a brake on an invalid tick; the next
        valid tick can advance the reserved stop. No automatic physical time.
        """
        if type(now_ms) is not int or now_ms<0 or now_ms<=self._last:
            self._seal("invalid_clock");raise ValueError("strictly increasing logical tick required")
        self._last=now_ms
        if self._sealed:return self._stop_step(now_ms)
        if stop is True or cancel is True:
            self._seal("explicit_stop" if stop is True else "explicit_cancel")
            return self._stop_step(now_ms)
        if any(type(x) is not bool for x in (request_drive,cancel,stop)):
            self._seal("malformed_control");return self._stop_step(now_ms)
        if witness is not None and type(witness) is Witness and witness.active is False:
            # Reject regardless of token freshness; even a malformed negative
            # witness may only reduce authority, never grant it.
            self._seal("withdrawal_or_negative_witness");return self._stop_step(now_ms)
        valid=(type(evidence) is EvidenceFrame and evidence.usable(now_ms)
            and evidence.sequence>self._evidence_sequence
            and (self._evidence_source is None or self._evidence_source is evidence.source))
        if not valid or revision is not RevisionEvidence.CLEAR:
            self._seal("evidence_invalid_or_uncertain");return self._stop_step(now_ms)
        self._evidence_sequence=evidence.sequence;self._evidence_source=evidence.source
        out=self._auth.frame(now_ms,prediction=evidence.command,confidence=evidence.confidence,
                             quality=True,revision=revision,witness=witness,emit=request_drive)
        if self._auth.phase in (Phase.CANCELLED,Phase.EXPIRED,Phase.UNCERTAIN,Phase.STOPPED):
            self._seal("authority_"+self._auth.phase.value);return self._stop_step(now_ms)
        if out is None:
            if self._state is ExecutionState.DRIVING:
                self._seal("no_current_approved_drive");return self._stop_step(now_ms)
            self._reason=self._auth.phase.value
            return self._snapshot(now_ms)
        # The only positive drive path. The explicit witness was independently
        # passed into the existing authorization gate; a score cannot forge it.
        if self._ticket is None:
            p=self._auth.proposal
            self._ticket=Dispatch(self._auth.session,now_ms,p.token,now_ms,p.expires_ms)
            self._rating=Rating(self._ticket,"integrated_fixed",STEP,True)
        if out.token!=self._ticket.nonce or out.time_ms!=now_ms or out.command!=evidence.command:
            self._seal("dispatch_mismatch");return self._stop_step(now_ms)
        def emit(cap):
            r=self._escrow.drive_pulse(self._ticket,now_ms,self._mode)
            if r is None or r.role!="drive" or r.ceiling!=cap or not self._escrow.consume(r):return False
            self._drive=self._drive.add(r.ceiling)
            # A dimensionless level, not velocity/force/real exposure. At
            # most two successful braking pulses return it to stipulated rest.
            self._level=min(2,self._level+1)
            return True
        ok=self._outer.execute(self._ticket,now_ms,self._rating,LocalHold(self._ticket,now_ms,True),emit)
        if not ok:
            self._seal("drive_or_reserve_denied");return self._stop_step(now_ms)
        self._state=ExecutionState.DRIVING;self._reason="approved_virtual_drive"
        return self._snapshot(now_ms,drive=True)
