"""Virtual recovery-only independent rearm witness.

A fresh low->high action is required on a SECOND local input after a
recoverable network failure. High polling alone is not a new confirmation.
A local transition is not proof of human will or physical sensor health.
No actuator, hardware interface, default promotion, or safety certification.
"""
from dataclasses import dataclass
from .async_authorization import AsyncAuthorization

@dataclass(frozen=True)
class RearmPrompt:
    session: str
    epoch: int
    command: str
    generation: int


class RearmWitness:
    """Independently clocked local input, distinct from the original stop.

    A trusted local adapter must sample the physical input anew for each
    prompt, attach the active prompt identity and monotonic sequence. A
    delayed packet cannot stand in for the local adapter. This abstraction
    does not implement trust roots or detect coordinated false readings.
    """
    def __init__(self, *, timeout=20, response_budget=250, low_dwell=5):
        if any(type(x) is not int or x<=0 for x in (timeout,response_budget,low_dwell)):
            raise ValueError("positive local timing bounds")
        if low_dwell>=response_budget or timeout>=response_budget:
            raise ValueError("bounded local response")
        self.timeout=timeout
        self.response_budget=response_budget
        self.low_dwell=low_dwell
        self.prompt=None
        self.generation=0
        self.now=None
        self.armed_at=None
        self.last=None
        self.sequence=-1
        self.last_observed=None
        self.low_since=None
        self.state="idle"
        self.reason="uninitialized"
        self.latched=False

    def latch(self, reason):
        if not self.latched:
            self.state="latched"
            self.reason=reason
            self.latched=True

    def tick(self, now):
        if type(now) is not int or now<0 or (self.now is not None and now<self.now):
            self.latch("rearm_clock")
            return False
        self.now=now
        if self.latched:return False
        if self.prompt is not None:
            if now-self.last>=self.timeout:
                self.latch("rearm_sample_timeout")
            elif self.state!="held" and now-self.armed_at>=self.response_budget:
                self.latch("rearm_no_fresh_confirmation")
        return not self.latched

    def arm(self, now, session, epoch, command):
        if (not self.tick(now) or not isinstance(session,str) or not session
                or type(epoch) is not int or epoch<=1 or not isinstance(command,str) or not command):
            raise ValueError("rearm binding")
        if self.prompt is not None and (session!=self.prompt.session or
                command!=self.prompt.command or epoch<=self.prompt.epoch):
            self.latch("rearm_epoch")
            raise ValueError("new recovery epoch required")
        self.generation+=1
        self.prompt=RearmPrompt(session,epoch,command,self.generation)
        self.armed_at=self.last=now
        self.low_since=None
        self.state="wait_low"
        self.reason="fresh_low_required"
        return self.prompt

    def observe(self, now, sequence, prompt, held, *, integrity_ok):
        if not self.tick(now) or self.prompt is None:return
        # No witness acceptance on unknown input/integrity. An explicit low
        # AFTER an accepted high is terminal, including duplicated events.
        if integrity_ok is not True or held is not True and held is not False:
            self.latch("rearm_input_uncertain")
            return
        if self.state=="held" and held is False:
            self.latch("rearm_released")
            return
        if prompt!=self.prompt:
            return  # no previous prompt can refresh liveness or create credit
        if type(sequence) is not int or sequence<0:
            self.latch("rearm_sequence")
            return
        if sequence<=self.sequence:return
        if self.last_observed is not None and now<=self.last_observed:
            self.latch("rearm_clock_no_progress")
            return
        self.last_observed=now
        self.sequence=sequence
        self.last=now
        if self.state=="held":
            return
        if held is False:
            if self.low_since is None:self.low_since=now
            self.state="wait_high"
            self.reason="fresh_high_required"
        else:
            if self.low_since is not None and now-self.low_since>=self.low_dwell:
                self.state="held"
                self.reason="new_local_confirmation"
            else:
                self.low_since=None
                self.state="wait_low"
                self.reason="fresh_low_required"

    def allows(self, now, prompt, *, sample_age=None, after_sequence=None):
        if not self.tick(now) or self.prompt!=prompt or self.state!="held":return False
        if sample_age is not None and now-self.last>sample_age:return False
        if after_sequence is not None and self.sequence<=after_sequence:return False
        return True


class LocalReauthorization(AsyncAuthorization):
    """Recovered epochs require fresh local rearm; baseline first epoch unchanged.

    Optional causal ordering: after both remote replies were observed, at
    least one NEW local high sample must be observed before the virtual
    frame. This uses local event order, not synchronized clocks. It still
    cannot resolve a physical release that has not reached ANY witness.
    """
    def __init__(self,primary_key,health_key,session,local_stop,rearm,*,
                 after_reply=True,sample_age=None,isolate_common=False,**kw):
        if not isinstance(rearm,RearmWitness) or rearm is local_stop:
            raise ValueError("separate local rearm input")
        if type(after_reply) is not bool or type(isolate_common) is not bool or (sample_age is not None and
                (type(sample_age) is not int or sample_age<0 or sample_age>=rearm.timeout)):
            raise ValueError("profile")
        super().__init__(primary_key,health_key,session,local_stop,**kw)
        self.rearm=rearm
        self.after_reply=after_reply
        self.sample_age=sample_age
        self.isolate_common=isolate_common
        self.reply_sequence=None
        self.prompt=None

    def tick(self, now):
        # Preserve absence of both answers BEFORE the parent clears an
        # expired challenge. This does not diagnose the physical cause.
        if (self.isolate_common and type(now) is int and self.deadline is not None
                and now>=self.deadline and self.pending and not self.received):
            self._stop("unresolved_joint_path_loss",True)
        if not super().tick(now):return False
        if self.epoch>1 and self.rearm.latched:
            self._stop("independent_rearm_latched",True)
        return not self.terminal

    def recover(self, now, command, local_now, *, rearm_now=None):
        if not self.rearm.tick(rearm_now):
            self._stop("independent_rearm_latched",True)
            raise ValueError("independent rearm unavailable")
        epoch=super().recover(now,command,local_now)
        try:self.prompt=self.rearm.arm(rearm_now,self.session,epoch,command)
        except ValueError:
            self._stop("independent_rearm_latched",True)
            raise
        self.reply_sequence=None
        return epoch

    def issue(self, now, frame, rearm_now=None):
        if not self.tick(now):return ()
        if self.epoch>1:
            if not self.rearm.allows(rearm_now,self.prompt):
                if self.rearm.latched:self._stop("independent_rearm_latched",True)
                return ()
        self.reply_sequence=None
        return super().issue(now,frame)

    def receive(self, now, primary=(), health=(), primary_revokes=(), health_revokes=()):
        super().receive(now,primary,health,primary_revokes,health_revokes)
        if self.epoch>1 and len(self.received)==2 and self.pending and self.reply_sequence is None:
            self.reply_sequence=self.rearm.sequence

    def virtual_frame(self, now, frame, local_now, *, predicted, quality_ok, revision_clear, rearm_now=None):
        # A requested stop or uncertain revision must never be hidden by
        # awaiting rearm (even if no challenge exists for this frame).
        if not self.tick(now) or self.state not in ("proposed","authorized"):return False
        if not self.local.allows(local_now):
            self._stop("local_stop",True);return False
        if revision_clear is not True:
            self._stop("revision_uncertain",True);return False
        if self.isolate_common and self.pending and frame==self.frame and not self.received:
            self._stop("unresolved_joint_path_loss",True)
            return False
        if self.epoch>1:
            if self.rearm.latched:
                self._stop("independent_rearm_latched",True);return False
            # While awaiting a new local action no remote challenge is sent.
            # A frame with outstanding challenge must consume/reject once.
            if not self.pending:return False
            if not self.rearm.allows(rearm_now,self.prompt,sample_age=self.sample_age,
                    after_sequence=self.reply_sequence if self.after_reply else None):
                self._stop("independent_rearm_latched" if self.rearm.latched else "missing_evidence",self.rearm.latched)
                return False
            if self.after_reply and self.reply_sequence is None:
                self._stop("missing_evidence")
                return False
        return super().virtual_frame(now,frame,local_now,predicted=predicted,
                        quality_ok=quality_ok,revision_clear=revision_clear)
