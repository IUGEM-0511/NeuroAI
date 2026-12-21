"""Versioned local-only SDK. Explicit source metadata and consent, virtual output only."""
from dataclasses import dataclass
from collections import deque
from typing import Optional
import numpy as np
from .command_data import CHANNELS,RATE,LABELS
from .reliable_stream import TimestampedInput


@dataclass(frozen=True)
class InputSpec:
    """Sample rows in declared electrode order and units; timestamps in seconds."""
    channels:tuple[str,...]=CHANNELS
    units:tuple[str,...]=("uV",)*len(CHANNELS)
    rate:float=RATE

    def __post_init__(self):
        object.__setattr__(self,"channels",tuple(self.channels))
        object.__setattr__(self,"units",tuple(self.units))
        if not np.isfinite(self.rate) or self.rate!=RATE:
            raise ValueError("Only verified 250 Hz live input is supported.")
        names=tuple(str(c).strip().upper() for c in self.channels)
        if len(names)!=len(self.units) or len(names)!=len(set(names)):
            raise ValueError("Invalid channel/unit metadata.")
        if not {c.upper() for c in CHANNELS}.issubset(names):
            raise ValueError("Required 17-channel montage missing.")


@dataclass(frozen=True)
class Decision:
    end_sample:int
    elapsed_seconds:float
    virtual_command:Optional[str]
    scores:Optional[tuple[float,...]]
    signal_valid:bool
    processing_ms:float


def decision_from_row(row):
    command=int(row["command"])
    scores=None if row["scores"] is None else tuple(float(x) for x in row["scores"])
    if command not in range(5) or (scores is not None and
            (len(scores)!=5 or not np.isfinite(scores).all())):
        raise ValueError("Invalid model output.")
    if not row["valid"]:
        command=0;scores=None
    return Decision(int(row["end_sample"]),float(row["t"]),LABELS[command] if command else None,
                    scores,bool(row["valid"]),float(row["processing_ms"]))


class ResearchSession:
    """A closed session never restarts implicitly. No recording or external actuation."""
    def __init__(self,decoder,spec:InputSpec,*,consent=False,max_packet_samples=2000):
        if not consent:raise PermissionError("Explicit EEG processing consent required.")
        if decoder.stopped or decoder.total!=0:raise ValueError("Require fresh decoder.")
        if max_packet_samples<1:raise ValueError("Invalid packet cap.")
        self.decoder=decoder;self.spec=spec;self.limit=int(max_packet_samples)
        self.closed=False;self.last=None;self.recent=deque(maxlen=250)
        self.input=TimestampedInput(decoder,spec.channels,spec.units,spec.rate,consent=True)

    @classmethod
    def from_profiles(cls,classical_path,hybrid_dir,profile_id,spec:InputSpec,*,consent=False,experimental=False):
        if not consent:raise PermissionError("Explicit EEG processing consent required.")
        from .hybrid_stream import HybridStream,load_hybrid_profile
        args=load_hybrid_profile(classical_path,hybrid_dir,profile_id)
        decoder=HybridStream(*args,consent=True,preserve_v08_gate=not experimental)
        return cls(decoder,spec,consent=True)

    def close(self):
        if not self.closed:
            self.closed=True;self.input.stop();self.recent.clear();self.last=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def push(self,samples,timestamps):
        if self.closed:raise RuntimeError("Session is closed; create a new consented session.")
        try:
            x=np.asarray(samples,dtype=float);t=np.asarray(timestamps,dtype=float)
            if t.ndim!=1 or x.ndim!=2 or x.shape!=(len(t),len(self.spec.channels)):
                raise ValueError("Invalid sample/timestamp shape.")
            if len(t)>self.limit:raise ValueError("Packet exceeds sample cap.")
            if not np.isfinite(x).all() or not np.isfinite(t).all():
                raise ValueError("Non-finite signal or timestamp.")
            if not len(t):return []
            dt=np.diff(t if self.last is None else np.r_[self.last,t])
            if (dt<=0).any() or (dt>1.75/RATE).any():raise ValueError("Timestamp discontinuity.")
            # Detect rate drift even when a device sends one or a few samples at a time.
            self.recent.extend(dt.tolist())
            if len(self.recent)>=50 and not .9/RATE<=np.mean(self.recent)<=1.1/RATE:
                raise ValueError("Rolling sample-rate mismatch.")
            out=[decision_from_row(row) for row in self.input.push(x,t)]
            self.last=float(t[-1])
            return out
        except Exception:
            self.close();raise


def open_lsl_session(source_id,classical_path,hybrid_dir,profile_id,*,consent=False,experimental=False):
    """Optional LSL reader with explicit source selection and existing arrival watchdog."""
    if not consent:raise PermissionError("Explicit EEG processing consent required.")
    from .hybrid_stream import HybridStream,load_hybrid_profile
    from .reliable_stream import connect_lsl
    decoder=HybridStream(*load_hybrid_profile(classical_path,hybrid_dir,profile_id),consent=True,
                         preserve_v08_gate=not experimental)
    reader=connect_lsl(source_id,decoder,consent=True)
    class Session:
        def __enter__(self):return self
        def __exit__(self,*args):self.close()
        def close(self):reader.close()
        def poll(self,timeout=.1,max_samples=250):
            try:return [decision_from_row(row) for row in reader.poll(timeout,max_samples)]
            except Exception:reader.close();raise
    return Session()
