"""Optional synthetic LSL SDK loopback: no real recording or external actuator."""
import argparse
import uuid
import numpy as np
from .command_data import CHANNELS,WINDOW
from .command_model import describe
from .reliable_model import fit_reliable
from .reliable_stream import ReliableStream,load_reliable_profile,connect_lsl


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",help="Optional local research profile; only synthetic samples are sent.")
    p.add_argument("--subject",type=int,default=1)
    p.add_argument("--adaptive",action="store_true",help="Test the v0.8 decoder.")
    p.add_argument("--hybrid",help="Local v0.9 profile directory; replay synthetic packets.")
    p.add_argument("--classical",default="reports/v0.8.0/local_profiles.json")
    a=p.parse_args()
    import pylsl
    rng=np.random.default_rng(75)
    if a.hybrid:
        from .hybrid_stream import HybridStream,load_hybrid_profile
        import torch
        torch.set_num_threads(1)
        decoder=HybridStream(*load_hybrid_profile(a.classical,a.hybrid,a.subject),consent=True)
    elif a.adaptive:
        from .adaptive_model import fit_adaptive
        from .adaptive_stream import AdaptiveStream,load_adaptive_profile
        if a.profile:
            args=load_adaptive_profile(a.profile,a.subject)
        else:
            x=rng.normal(size=(42,len(CHANNELS),WINDOW)).astype(np.float32)
            model=fit_adaptive(describe(x),np.tile(np.arange(-2,5),6))
            policy={"active":.8,"intent":.5,"margin":.05,"dwell":2,"release":.35,
                    "release_windows":2,"cooldown":3,"risk_weight":.75,"smooth":.6}
            args=(model,.75,.5,policy)
        decoder=AdaptiveStream(*args,consent=True)
    elif a.profile:
        model,w,policy=load_reliable_profile(a.profile,a.subject)
        decoder=ReliableStream(model,w,policy,consent=True)
    else:
        x=rng.normal(size=(30,len(CHANNELS),WINDOW)).astype(np.float32)
        model=fit_reliable(describe(x),np.tile(np.arange(5),6));w=.5
        policy={"active":.8,"intent":.5,"margin":.05,"dwell":2,"release":.35,"release_windows":2,"cooldown":3}
        decoder=ReliableStream(model,w,policy,consent=True)
    source="neuroai-synthetic-loopback-"+str(uuid.uuid4())
    info=pylsl.StreamInfo("NeuroAI synthetic test","EEG",len(CHANNELS),250,"float32",source)
    channels=info.desc().append_child("channels")
    for c in CHANNELS:
        q=channels.append_child("channel");q.append_child_value("label",c);q.append_child_value("unit","uV")
    outlet=pylsl.StreamOutlet(info)
    reader=connect_lsl(source,decoder,consent=True)
    try:
        if not outlet.wait_for_consumers(3):raise RuntimeError("Synthetic consumer unavailable.")
        x=rng.normal(size=(500,17)).astype(np.float32)
        outlet.push_chunk(x.tolist(),timestamp=pylsl.local_clock())
        events=[]
        for _ in range(10):
            events.extend(reader.poll(timeout=.05,max_samples=250))
            if decoder.total>=500:break
        if decoder.total!=500 or len(events)!=2:raise AssertionError("Unexpected decoded window count.")
        print("LSL synthetic loopback passed:",pylsl.__version__,"500 samples / 2 decoded windows.")
    finally:reader.close()
    if not decoder.stopped:raise AssertionError("Stop latch failed.")

if __name__=="__main__":main()
