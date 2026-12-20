"""Personalized v0.8 virtual stream; reuses v0.7 timestamp and LSL guards."""
import json
from pathlib import Path
import numpy as np
from .command_model import describe
from .reliable_stream import ReliableStream
from .adaptive_model import AdaptiveGate,predict_adaptive


def load_adaptive_profile(path,profile_id):
    data=json.loads(Path(path).read_text())
    if data.get("format")!="neuroai-adaptive-v1":
        raise ValueError("Invalid local v0.8 profile.")
    def convert(v):
        if isinstance(v,dict):return {k:convert(x) for k,x in v.items()}
        if isinstance(v,list):return np.asarray(v)
        return v
    k=str(profile_id)
    return (convert(data["models"][k]),float(data["intent_weight"]),
            float(data["classification_risk_weight"]),data["policies"][k])


class AdaptiveStream(ReliableStream):
    """Frozen calibrated profile, causal score smoothing, virtual commands only."""
    def __init__(self,model,intent_weight,class_risk_weight,policy,*,consent=False):
        if not consent:raise PermissionError("Explicit recording/processing consent required.")
        if not 0<=intent_weight<=1 or not 0<=class_risk_weight<=1:
            raise ValueError("Invalid fusion weights.")
        self.model=model;self.weight=intent_weight;self.class_risk_weight=class_risk_weight
        self.gate=AdaptiveGate(policy);self.resume()

    def _predict_step(self,ep):
        p,risk,fix,i=predict_adaptive(describe(ep),self.model,self.weight,self.class_risk_weight)
        return self.gate.step(float(risk[0]),float(fix[0]),i[0]),p[0].tolist()

    def _invalid_step(self):
        return self.gate.step(0,0,np.zeros(4),False)
