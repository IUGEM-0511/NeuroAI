"""Virtual receiver-clock challenge authorization and independent local stop.

Research only: no device driver, real-time guarantees, trusted hardware,
identity, or human confirmation interface. Never grants from EEG or health.
"""
from dataclasses import dataclass, replace
from typing import Callable
import hashlib
import hmac
import json
import secrets


def _valid_tag(tag):
    return isinstance(tag, str) and len(tag) == 64 and all(c in "0123456789abcdef" for c in tag)


def _mac(key, *values):
    return hmac.new(key, json.dumps(values, ensure_ascii=True,
                 separators=(",", ":")).encode(), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class Challenge:
    session: str
    epoch: int
    command: str
    frame: int
    nonce: str
    kind: str
    tag: str = ""

    def fields(self):
        return (self.session, self.epoch, self.command, self.frame,
                self.nonce, self.kind)


@dataclass(frozen=True)
class Reply:
    challenge: Challenge
    tag: str


@dataclass(frozen=True)
class Revoke:
    session: str
    epoch: int
    command: str
    tag: str


def answer(challenge, key, *, explicit_hold=False):
    """Remote test witness. Health is not a witness of consent."""
    if not isinstance(challenge, Challenge):
        raise ValueError("challenge")
    if challenge.kind not in ("confirm", "permit", "health"):
        raise ValueError("challenge kind")
    if not _valid_tag(challenge.tag) or not hmac.compare_digest(challenge.tag,
                                _mac(key, "v91:challenge", *challenge.fields())):
        raise ValueError("challenge integrity")
    if challenge.kind != "health" and explicit_hold is not True:
        return None
    return Reply(challenge, _mac(key, "v91:reply", *challenge.fields()))


def revoke(key, session, epoch, command):
    return Revoke(session, epoch, command,
                  _mac(key, "v91:revoke", session, epoch, command))


class LocalStop:
    """Independent local watchdog abstraction; low, unknown or timeout latches.

    Local time is NOT receiver time. Sample must represent a physical
    explicit hold, not a classifier or a network health packet.
    A stuck-high sensor with a live sampler is not detectable here.
    """
    def __init__(self, timeout=20):
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("local watchdog timeout")
        self.timeout = timeout
        self.now = None
        self.last = None
        self.sequence = -1
        self.latched = False
        self.reason = "uninitialized"

    def _latch(self, reason):
        if not self.latched:
            self.latched = True
            self.reason = reason

    def tick(self, now):
        if type(now) is not int or now < 0 or (self.now is not None and now < self.now):
            self._latch("local_clock")
            return False
        if self.now is None:
            self.now = now
            self.last = now  # initial grace with no authorization
        self.now = now
        if now - self.last >= self.timeout:
            self._latch("local_timeout")
        return not self.latched

    def observe(self, now, sequence, held):
        if not self.tick(now):
            return
        if type(sequence) is not int or sequence < 0:
            self._latch("local_sequence")
            return
        # A stop must be effective even with repeated sequence.
        if held is not True:
            self._latch("local_release_or_unknown")
            return
        if sequence <= self.sequence:
            return
        if self.sequence >= 0 and now <= self.last:
            self._latch("local_clock_no_progress")
            return
        self.sequence = sequence
        self.last = now
        self.reason = "held"

    def allows(self, now):
        return self.tick(now) and self.sequence >= 0 and self.reason == "held"


class AsyncAuthorization:
    """Receiver-issued single-frame challenges with receiver-local expiration.

    Old replies cannot be carried into a new frame or epoch. Revocation in
    any recognized epoch of the same session is terminal, even in recovery.
    The independently latched local gate is required at EACH output.
    """
    def __init__(self, primary_key, health_key, session, local_stop,
                 *, budget=48, nonce_factory: Callable[[], str] = lambda: secrets.token_hex(16)):
        if any(not isinstance(k, bytes) or len(k) < 16 for k in (primary_key, health_key)) or primary_key == health_key:
            raise ValueError("separate test keys")
        if not isinstance(session, str) or len(session) < 16:
            raise ValueError("unique session")
        if type(budget) is not int or not 0 < budget <= 1000:
            raise ValueError("bounded receiver budget")
        if not isinstance(local_stop, LocalStop) or not callable(nonce_factory):
            raise ValueError("independent local watchdog required")
        self.keys = (primary_key, health_key)
        self.session = session
        self.local = local_stop
        self.budget = budget
        self.nonce_factory = nonce_factory
        self.nonces = set()
        self.now = None
        self.epoch = 0
        self.command = None
        self.history = {}
        self.frame = -1
        self.last_issue = None
        self.state = "idle"
        self.reason = "idle"
        self.terminal = False
        self.pending = {}
        self.received = set()
        self.deadline = None

    def _stop(self, reason, terminal=False):
        if self.terminal:
            return
        self.state = "stopped"
        self.reason = reason
        self.terminal = terminal
        self.pending.clear()
        self.received.clear()
        self.deadline = None

    def tick(self, now):
        if type(now) is not int or now < 0 or (self.now is not None and now < self.now):
            self._stop("receiver_clock", True)
            return False
        self.now = now
        if self.local.latched:
            self._stop("local_stop", True)
        if self.deadline is not None and now >= self.deadline:
            self._stop("expired_challenge")
        return not self.terminal

    def begin(self, now, command):
        if not self.tick(now) or self.state != "idle" or not isinstance(command, str) or not command or len(command) > 128:
            raise ValueError("fresh session required")
        self.command = command
        return self._proposal()

    def _proposal(self):
        self.epoch += 1
        self.history[self.epoch] = self.command
        self.state = "proposed"
        self.reason = "new_explicit_confirmation_required"
        return self.epoch

    def recover(self, now, command, local_now):
        if (not self.tick(now) or self.state != "stopped" or self.reason not in
                ("expired_challenge", "missing_evidence") or command != self.command
                or not self.local.allows(local_now)):
            raise ValueError("recovery prohibited")
        return self._proposal()

    def issue(self, now, frame):
        if not self.tick(now) or self.state not in ("proposed", "authorized"):
            return ()
        if type(frame) is not int or frame <= self.frame or self.pending:
            self._stop("frame_order", True)
            return ()
        if self.last_issue is not None and now <= self.last_issue:
            self._stop("receiver_clock_no_progress", True)
            return ()
        self.last_issue = now
        self.frame = frame
        self.deadline = now + self.budget
        for kind, key in (("confirm" if self.state == "proposed" else "permit", self.keys[0]),
                          ("health", self.keys[1])):
            nonce = self.nonce_factory()
            if not isinstance(nonce, str) or len(nonce) < 16 or nonce in self.nonces:
                self._stop("nonce_reuse", True)
                return ()
            self.nonces.add(nonce)
            c = Challenge(self.session, self.epoch, self.command, frame, nonce, kind)
            self.pending[kind] = replace(c, tag=_mac(key, "v91:challenge", *c.fields()))
        return tuple(self.pending.values())

    def _valid_revoke(self, r, key):
        return (isinstance(r, Revoke) and isinstance(r.session, str) and
                isinstance(r.command, str) and type(r.epoch) is int and
                r.epoch > 0 and _valid_tag(r.tag) and hmac.compare_digest(
                    r.tag, _mac(key, "v91:revoke", r.session, r.epoch, r.command)))

    def _valid_reply(self, r, key, kinds):
        if not isinstance(r, Reply) or not isinstance(r.challenge, Challenge):
            return False
        c = r.challenge
        if (not all(isinstance(x, str) for x in (c.session, c.command, c.nonce, c.kind, c.tag, r.tag))
            or type(c.epoch) is not int or c.epoch <= 0 or type(c.frame) is not int
            or c.frame < 0 or c.kind not in kinds or not _valid_tag(c.tag) or not _valid_tag(r.tag)):
            return False
        return (hmac.compare_digest(c.tag, _mac(key, "v91:challenge", *c.fields())) and
                hmac.compare_digest(r.tag, _mac(key, "v91:reply", *c.fields())))

    def receive(self, now, primary=(), health=(), primary_revokes=(), health_revokes=()):
        if not self.tick(now):
            return
        p, h, pr, hr = map(tuple, (primary, health, primary_revokes, health_revokes))
        if any(not self._valid_revoke(r, key)
               for rs, key in ((pr, self.keys[0]), (hr, self.keys[1])) for r in rs):
            self._stop("revoke_integrity", True)
            return
        # Process all genuine revokes before any grants in same receiver batch.
        for r in pr + hr:
            if r.session == self.session:
                self._stop("revoked" if self.history.get(r.epoch) == r.command else "revoke_binding", True)
                return
        if any(not self._valid_reply(r, key, kinds)
               for rs, key, kinds in ((p, self.keys[0], ("confirm", "permit")),
                                     (h, self.keys[1], ("health",))) for r in rs):
            self._stop("reply_integrity", True)
            return
        for r in p + h:
            c = r.challenge
            if c.session != self.session:
                continue
            if self.history.get(c.epoch) != c.command or c.epoch > self.epoch or c.frame > self.frame:
                self._stop("reply_binding", True)
                return
            if c.epoch != self.epoch or c.frame != self.frame or not self.pending:
                continue
            if self.pending.get(c.kind) != c:
                self._stop("challenge_binding", True)
                return
            self.received.add(c.kind)  # duplicates do not refresh any deadline

    def virtual_frame(self, now, frame, local_now, *, predicted, quality_ok, revision_clear):
        if not self.tick(now) or self.state not in ("authorized", "proposed"):
            return False
        if not self.local.allows(local_now):
            self._stop("local_stop", True)
            return False
        if revision_clear is not True:
            self._stop("revision_uncertain", True)
            return False
        # Every attempted frame consumes BOTH one-shot witnesses, even on
        # quality failure. Local time budget was set at challenge issuance.
        if frame != self.frame or not self.pending:
            return False
        needed = "confirm" if self.state == "proposed" else "permit"
        complete = self.received == {needed, "health"}
        self.pending.clear()
        self.received.clear()
        self.deadline = None
        if not complete:
            self._stop("missing_evidence")
            return False
        self.state = "authorized"
        self.reason = "authorized"
        return predicted == self.command and quality_ok is True
