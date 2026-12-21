"""Fail-closed 17-channel virtual EEG decoder and optional explicit LSL input."""
import json
from collections import deque
from pathlib import Path
import time
import numpy as np
from .command_data import CHANNELS,RATE,WINDOW,STEP,quality,LABELS
from .command_model import describe
from .reliable_model import predict_reliable,ReleaseGate


def load_reliable_profile(path,subject):
    d=json.loads(Path(path).read_text())
    if d.get("format")!="neuroai-reliable-v1":raise ValueError("Invalid local v0.7 profile.")
    def conv(v):
        if isinstance(v,dict):return {k:conv(x) for k,x in v.items()}
        if isinstance(v,list):return np.asarray(v)
        return v
    return conv(d["models"][str(subject)]),float(d["weight"]),d["policy"]


class ReliableStream:
    """Sequence-indexed microvolt input. No actuation, recording, or network output."""
    def __init__(self,model,weight,policy,*,consent=False):
        if not consent:raise PermissionError("Explicit recording/processing consent required.")
        if not 0<=weight<=1:raise ValueError("Invalid fusion weight.")
        self.model=model;self.weight=weight;self.gate=ReleaseGate(policy);self.resume()

    def resume(self):
        self.buffer=np.empty((len(CHANNELS),0),np.float32)
        self.total=0;self.next_end=WINDOW;self.stopped=False;self.gate.reset()

    def stop(self):
        self.stopped=True;self.gate.reset();self.buffer=np.empty((len(CHANNELS),0),np.float32)

    def _predict_step(self,ep):
        p,a,i=predict_reliable(describe(ep),self.model,self.weight)
        return self.gate.step(float(a[0]),i[0]),p[0].tolist()

    def _invalid_step(self):
        return self.gate.step(0,np.zeros(4),False)

    def push(self,chunk,*,start_index):
        if self.stopped:return []
        try:x=np.array(chunk,dtype=np.float32,copy=True)
        except (ValueError,TypeError):
            self.stop();raise
        if x.ndim!=2 or x.shape[0]!=len(CHANNELS) or start_index!=self.total:
            self.stop();raise ValueError("Invalid montage or missing/out-of-order samples; stopped.")
        base=self.total-self.buffer.shape[1];data=np.concatenate([self.buffer,x],axis=1)
        self.total+=x.shape[1];out=[]
        while self.next_end<=self.total:
            end=self.next_end-base;ep=data[:,end-WINDOW:end][None]
            valid=bool(quality(ep)[0]);t0=time.perf_counter()
            if valid:
                code,scores=self._predict_step(ep)
            else:
                code=self._invalid_step();scores=None
            out.append({"end_sample":self.next_end,"t":self.next_end/RATE,"command":code,
                        "label":LABELS[code],"scores":scores,"valid":valid,
                        "processing_ms":(time.perf_counter()-t0)*1000})
            self.next_end+=STEP
        self.buffer=data[:,-WINDOW:].copy()
        return out


UNIT_SCALE={"uv":1.,"µv":1.,"μv":1.,"microvolt":1.,"microvolts":1.,"mv":1000.,"v":1000000.}


class TimestampedInput:
    """Reorder known electrodes, convert explicit units, reject timing discontinuities.

    Takes sample rows and source timestamps. A discontinuity stops processing;
    the caller must deliberately construct/restart the session. No guessing of
    montage, missing channels, units, or resampling.
    """
    def __init__(self,decoder,labels,units,rate,*,consent=False):
        if not consent:raise PermissionError("Explicit consent required.")
        if not np.isfinite(rate) or rate!=RATE:raise ValueError("Require 250 Hz source.")
        names=[str(c).strip().upper() for c in labels]
        if len(names)!=len(units) or len(set(names))!=len(names):raise ValueError("Invalid channel metadata.")
        try:
            self.order=[names.index(c.upper()) for c in CHANNELS]
            self.scales=np.array([UNIT_SCALE[str(units[i]).strip().lower()] for i in self.order])
        except (ValueError,KeyError) as e:raise ValueError("Missing required channel or explicit unit.") from e
        self.width=len(names);self.decoder=decoder;self.last=None;self.recent_dt=deque(maxlen=250)

    def stop(self):self.decoder.stop()

    def push(self,samples,timestamps):
        if self.decoder.stopped:return []
        try:x=np.asarray(samples,dtype=float);t=np.asarray(timestamps,dtype=float)
        except (ValueError,TypeError):
            self.stop();raise
        if x.size==0 and t.size==0:return []
        if t.ndim!=1 or x.ndim!=2 or x.shape!=(len(t),self.width) or not np.isfinite(t).all():
            self.stop();raise ValueError("Malformed samples or timestamps.")
        prior=t if self.last is None else np.r_[self.last,t]
        dt=np.diff(prior)
        if (dt<=0).any() or (dt>1.75/RATE).any() or (len(dt)>=50 and not .9/RATE<=np.median(dt)<=1.1/RATE):
            self.stop();raise ValueError("Timestamp gap, reversal or sampling-rate mismatch; stopped.")
        self.recent_dt.extend(dt.tolist())
        if len(self.recent_dt)>=50 and not .9/RATE<=np.mean(self.recent_dt)<=1.1/RATE:
            self.stop();raise ValueError("Rolling sampling-rate mismatch; stopped.")
        self.last=float(t[-1])
        try:
            return self.decoder.push((x[:,self.order]*self.scales[None]).T,start_index=self.decoder.total)
        except Exception:
            self.stop();raise


class LSLReader:
    """Optional live inlet; explicit source selection and consent. Virtual outputs only."""
    def __init__(self,inlet,decoder,*,consent=False,clock=time.monotonic,stale_timeout=1.0):
        if not consent:raise PermissionError("Explicit consent required.")
        self.inlet=inlet;self.clock=clock;self.stale_timeout=stale_timeout
        if not np.isfinite(stale_timeout) or stale_timeout<=0:raise ValueError("Invalid timeout.")
        self.last_arrival=clock();self.closed=False
        info=inlet.info(timeout=5.0)
        if info.type().upper()!="EEG":raise ValueError("Require EEG stream type.")
        n=info.channel_count();node=info.desc().child("channels").child("channel")
        labels=[];units=[]
        for _ in range(n):
            labels.append(node.child_value("label"));units.append(node.child_value("unit"))
            node=node.next_sibling()
        self.adapter=TimestampedInput(decoder,labels,units,info.nominal_srate(),consent=True)

    def close(self):
        if not self.closed:
            self.closed=True;self.adapter.stop()
            self.inlet.close_stream()

    def poll(self,timeout=.1,max_samples=250):
        if self.closed:return []
        if timeout<0 or timeout>.5 or max_samples<=0:raise ValueError("Unsafe polling parameters.")
        try:
            if hasattr(self.inlet,"was_clock_reset") and self.inlet.was_clock_reset():
                raise RuntimeError("Source clock reset.")
            samples,ts=self.inlet.pull_chunk(timeout=timeout,max_samples=max_samples)
            if len(samples):
                if self.clock()-self.last_arrival>=self.stale_timeout:
                    raise TimeoutError("EEG arrival watchdog expired; explicit restart required.")
                out=self.adapter.push(samples,ts);self.last_arrival=self.clock();return out
            if len(ts):raise ValueError("Timestamp/sample mismatch.")
            if self.clock()-self.last_arrival>=self.stale_timeout:
                raise TimeoutError("EEG arrival watchdog expired; explicit restart required.")
            return []
        except Exception:
            self.close();raise


def connect_lsl(source_id,decoder,*,consent=False):
    """Open only the explicit named source_id; optional pylsl and liblsl needed."""
    if not consent:raise PermissionError("Explicit consent required.")
    if not str(source_id).strip():raise ValueError("Exact source_id required.")
    import pylsl
    matches=pylsl.resolve_byprop("source_id",str(source_id),minimum=1,timeout=5.0)
    matches=[x for x in matches if x.source_id()==source_id and x.type().upper()=="EEG"]
    if len(matches)!=1:raise ValueError("Expected exactly one EEG source.")
    inlet=pylsl.StreamInlet(matches[0],max_buflen=10,recover=False)
    try:
        inlet.open_stream(timeout=5.0)
        return LSLReader(inlet,decoder,consent=True)
    except Exception:
        inlet.close_stream();decoder.stop();raise
