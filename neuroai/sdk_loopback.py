"""Optional v1 SDK synthetic LSL loopback using previously fitted local profiles."""
import argparse,uuid
import numpy as np
from .command_data import CHANNELS
from .api import open_lsl_session


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classical",default="reports/v0.8.0/local_profiles.json")
    p.add_argument("--hybrid",default="reports/v0.9.0");p.add_argument("--profile",type=int,default=1)
    a=p.parse_args()
    import torch,pylsl
    torch.set_num_threads(1)
    source="neuroai-v1-synthetic-"+str(uuid.uuid4())
    info=pylsl.StreamInfo("NeuroAI synthetic SDK test","EEG",len(CHANNELS),250,"float32",source)
    channels=info.desc().append_child("channels")
    for c in CHANNELS:
        q=channels.append_child("channel");q.append_child_value("label",c);q.append_child_value("unit","uV")
    outlet=pylsl.StreamOutlet(info)
    with open_lsl_session(source,a.classical,a.hybrid,a.profile,consent=True) as client:
        if not outlet.wait_for_consumers(3):raise RuntimeError("Synthetic consumer unavailable.")
        samples=np.random.default_rng(75).normal(size=(500,17)).astype(np.float32)
        outlet.push_chunk(samples.tolist(),timestamp=pylsl.local_clock())
        events=[]
        for _ in range(10):
            events.extend(client.poll(timeout=.05,max_samples=250))
            if len(events)>=2:break
        if len(events)!=2 or events[-1].end_sample!=500:raise AssertionError("Unexpected decode count.")
        print("v1 SDK synthetic LSL loopback passed:",pylsl.__version__,"500 samples / 2 virtual decisions.")
if __name__=="__main__":main()
