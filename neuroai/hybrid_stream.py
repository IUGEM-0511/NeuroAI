"""Frozen EEGNet-inspired + classical virtual decoder; local profile files only."""
import json
from pathlib import Path
import numpy as np
import torch
from .adaptive_model import AdaptiveGate,predict_adaptive
from .adaptive_stream import load_adaptive_profile
from .command_model import describe
from .hybrid_model import CompactEEGNet,neural_probs,mix_intent
from .reliable_stream import ReliableStream


def load_hybrid_profile(classical_path,hybrid_dir,profile_id):
    folder=Path(hybrid_dir)
    info=json.loads((folder/"hybrid_config.json").read_text())
    if info.get("format")!="neuroai-hybrid-v1":raise ValueError("Invalid hybrid config.")
    classical=load_adaptive_profile(classical_path,profile_id)
    # Weight-only deserialization. Never load an arbitrary Python checkpoint.
    states=torch.load(folder/"private_neural_weights.pt",map_location="cpu",weights_only=True)
    net=CompactEEGNet()
    net.load_state_dict(states[str(profile_id)],strict=True)
    return classical,net.eval(),info


class HybridStream(ReliableStream):
    """Only virtual commands; explicit consent and existing v0.7 input guards."""
    def __init__(self,classical,network,config,*,consent=False,preserve_v08_gate=False):
        if not consent:raise PermissionError("Explicit signal processing consent required.")
        self.model,self.weight,self.class_risk_weight,_=classical
        self.net=network.eval();self.config=dict(config)
        if preserve_v08_gate:
            self.config.update({"command_neural_weight":0.,"policy":dict(classical[3])})
        for k in ("classification_neural_weight","command_neural_weight"):
            if not 0<=self.config[k]<=1:raise ValueError("Invalid neural weight.")
        self.gate=AdaptiveGate(self.config["policy"]);self.resume()

    def _predict_step(self,ep):
        _,r,b,cl=predict_adaptive(describe(ep),self.model,self.weight,self.class_risk_weight)
        if self.config["classification_neural_weight"] or self.config["command_neural_weight"]:
            nn=neural_probs(self.net,ep)
        else:nn=cl
        a=self.class_risk_weight*r+(1-self.class_risk_weight)*b
        ci=mix_intent(cl,nn,self.config["classification_neural_weight"])
        pi=mix_intent(cl,nn,self.config["command_neural_weight"])
        scores=np.column_stack((1-a,a[:,None]*ci))[0].tolist()
        return self.gate.step(float(r[0]),float(b[0]),pi[0]),scores

    def _invalid_step(self):
        return self.gate.step(0,0,np.zeros(4),False)
