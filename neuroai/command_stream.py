"""Explicitly configured non-invasive EEG chunk input, no recording or actuator APIs."""
import json
from pathlib import Path
import numpy as np
from .command_data import CHANNELS,RATE,WINDOW,STEP,quality,LABELS
from .command_model import describe,predict_hierarchy,CommandGate


def load_local_profile(path,subject):
    data=json.loads(Path(path).read_text())
    if data.get("format")!="neuroai-command-v1":raise ValueError("Incompatible local profile.")
    def convert(v):
        if isinstance(v,dict):return {k:convert(x) for k,x in v.items()}
        if isinstance(v,list):return np.asarray(v)
        return v
    return convert(data["models"][str(subject)]),data["gate"]


class StreamDecoder:
    """Feed ordered microvolt chunks; use only a completed 375-sample window.

    The caller must supply consenting device data with verified channel order,
    units, actual sampling rate and sequence indexes. No live device is opened.
    Outputs are simulation commands only. A sequence gap stops the decoder.
    """
    def __init__(self,model,gate_config,channels,sample_rate,*,consent=False):
        if not consent:raise ValueError("Explicit consent required.")
        if tuple(channels)!=CHANNELS or sample_rate!=RATE:
            raise ValueError("Require exact 17-channel order and 250 Hz microvolt data.")
        self.model=model
        self.gate=CommandGate(gate_config["active"],gate_config["intent"])
        self.resume()

    def resume(self):
        self.buffer=np.empty((len(CHANNELS),0),np.float32)
        self.total=0;self.next_end=WINDOW;self.stopped=False;self.gate.reset()

    def stop(self):
        self.stopped=True;self.gate.reset()

    def push(self,chunk,*,start_index):
        x=np.asarray(chunk,dtype=np.float32)
        if x.ndim!=2 or x.shape[0]!=len(CHANNELS):
            self.stop();raise ValueError("Expected 17 channels x samples.")
        if self.stopped:return []
        if start_index!=self.total:
            self.stop();raise ValueError("Missing or out-of-order samples; stopped.")
        base=self.total-self.buffer.shape[1]
        data=np.concatenate((self.buffer,x),axis=1)
        self.total+=x.shape[1];events=[]
        while self.next_end<=self.total:
            end=self.next_end-base
            ep=data[:,end-WINDOW:end][None]
            valid=bool(quality(ep)[0])
            if valid:
                p,a,i=predict_hierarchy(describe(ep),self.model)
                cmd=self.gate.step(float(a[0]),i[0])
                scores=p[0].tolist()
            else:
                cmd=self.gate.step(0,np.zeros(4),False);scores=None
            events.append({"end_sample":self.next_end,"t":self.next_end/RATE,
                           "command":cmd,"label":LABELS[cmd],"scores":scores,"valid":valid})
            self.next_end+=STEP
        self.buffer=data[:,-WINDOW:].copy()
        return events
