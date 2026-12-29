"""Deny-only neural revision witness. Virtual research, not authenticated I/O."""
from enum import Enum
from .revocable_intent import RevocableGate

class RevisionEvidence(str,Enum):
    CLEAR="clear"
    UNCERTAIN="uncertain"
    SUSPECTED="suspected"

class RevisionGuard(RevocableGate):
    """Existing grant state machine; neural witness can only inhibit.

    CLEAR removes one veto, never substitutes for a fresh explicit token.
    SUSPECTED/UNCERTAIN invalidate a pending grant without claiming user cancellation; explicit cancel/stop
    retain priority. One monotonic frame conveys all available inputs.
    This is not a hardware or security boundary.
    """
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.last_revision_evidence=RevisionEvidence.UNCERTAIN

    def frame(self,now_ms,*,revision=RevisionEvidence.UNCERTAIN,prediction=None,
              confidence=None,quality=False,confirmation_token=None,cancellation=False,
              stop=False,emit=False):
        self.last_revision_evidence=revision if isinstance(revision,RevisionEvidence) else RevisionEvidence.UNCERTAIN
        if cancellation is True or stop is True:
            return super().frame(now_ms,cancellation=cancellation,stop=stop)
        if revision is not RevisionEvidence.CLEAR:
            return super().frame(now_ms,quality=False)
        return super().frame(now_ms,prediction=prediction,confidence=confidence,quality=quality,
                             confirmation_token=confirmation_token,cancellation=cancellation,stop=stop,emit=emit)
