"""Loopback-only browser dashboard for synthetic input or opt-in local EEG replay.

No real-world actuation, cloud calls, recording upload, or unrestricted file serving.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from importlib.resources import files
from threading import Lock
import numpy as np
import torch
from .command_data import CHANNELS,RATE,WINDOW,STEP,A_IX,runs
from .command_model import describe
from .adaptive_model import fit_adaptive
from .hybrid_model import initialize
from .hybrid_stream import HybridStream,load_hybrid_profile

DEFAULT_POLICY={"risk_weight":.5,"smooth":.6,"active":.8,"intent":.5,"margin":.05,
                "dwell":2,"release":.3,"release_windows":2,"cooldown":3}
DEMO_CHANNELS=("C3","Cz","C4","CPz")
IX=[CHANNELS.index(c) for c in DEMO_CHANNELS]


def synthetic_decoder():
    rng=np.random.default_rng(13)
    x=rng.normal(size=(42,len(CHANNELS),WINDOW)).astype(np.float32)
    model=fit_adaptive(describe(x),np.tile(np.arange(-2,5),6))
    # Untrained neural head is disabled for default demo. Demonstrates real
    # streaming/quality/UI plumbing, not model performance or actual EEG.
    config={"classification_neural_weight":0.,"command_neural_weight":0.,"policy":DEFAULT_POLICY}
    return HybridStream((model,.5,.0,DEFAULT_POLICY),initialize(13),config,consent=True)


class DashboardSession:
    def __init__(self,decoder,replay=None):
        self.decoder=decoder;self.replay=replay
        self.mode="synthetic" if replay is None else "local replay"
        if replay is not None and (replay.ndim!=2 or replay.shape[0]!=len(CHANNELS)):
            raise ValueError("Invalid replay montage.")
        self.lock=Lock();self.reset()

    def reset(self):
        self.decoder.resume();self.offset=0;self.cursor=[0,0];self.events=0
        self.rng=np.random.default_rng(902);self.latest=None
        self.wave=np.empty((len(IX),0),np.float32)
        return self.snapshot("ready")

    def snapshot(self,state):
        return {"mode":self.mode,"state":state,"channels":DEMO_CHANNELS,
                "sample_rate":RATE,"elapsed":self.offset/RATE,"scores":None if self.latest is None else self.latest["scores"],
                "signal_valid":None if self.latest is None else self.latest["valid"],
                "processing_ms":None if self.latest is None else self.latest["processing_ms"],
                "command":None if self.latest is None else self.latest["label"],
                "command_count":self.events,"cursor":self.cursor,"wave":self.wave.tolist()}

    def step(self):
        if self.decoder.stopped:return self.snapshot("stopped")
        if self.replay is None:
            t=(self.offset+np.arange(STEP))/RATE
            f=np.linspace(8,13,len(CHANNELS))[:,None]
            x=(7*np.sin(2*np.pi*f*t)+2*np.sin(2*np.pi*19*t)+self.rng.normal(0,2,(len(CHANNELS),STEP))).astype(np.float32)
        else:
            x=self.replay[:,self.offset:self.offset+STEP]
            if len(x.T)<STEP:
                self.decoder.stop();return self.snapshot("finished")
        rows=self.decoder.push(x,start_index=self.offset);self.offset+=x.shape[1]
        self.wave=np.concatenate([self.wave,x[IX]],axis=1)[:,-500:]
        # Never serialize non-finite raw values into JSON; retain the quality flag.
        self.wave=np.nan_to_num(self.wave,nan=0.,posinf=0.,neginf=0.)
        for r in rows:
            self.latest=r
            if r["command"]:
                self.events+=1
                dx,dy={1:(-1,0),2:(1,0),3:(0,-1),4:(0,1)}[r["command"]]
                self.cursor=[max(-4,min(4,self.cursor[0]+dx)),max(-4,min(4,self.cursor[1]+dy))]
        return self.snapshot("running")

    def action(self,name):
        with self.lock:
            if name=="step":return self.step()
            if name=="stop":
                self.decoder.stop();self.latest=None;return self.snapshot("stopped")
            if name=="reset":return self.reset()
            if name=="status":return self.snapshot("stopped" if self.decoder.stopped else "ready")
            raise ValueError("Unknown action.")


def server_for(session,port=8765):
    # One static HTML document only, no arbitrary paths and no CORS.
    page=files("neuroai").joinpath("resources","signal_lab.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def host_ok(self):
            local=f"127.0.0.1:{self.server.server_port}"
            return self.headers.get("Host")==local and self.headers.get("Origin") in (None,"http://"+local)
        def respond(self,code,data,mime):
            self.send_response(code);self.send_header("Content-Type",mime)
            self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if not self.host_ok():self.respond(403,b"Forbidden","text/plain");return
            if self.path=="/":self.respond(200,page,"text/html; charset=utf-8")
            else:self.respond(404,b"Not found","text/plain")
        def do_POST(self):
            if not self.host_ok():self.respond(403,b"Forbidden","text/plain");return
            if self.path!="/api/action" or self.headers.get("Content-Type")!="application/json":
                self.respond(400,b"Bad request","text/plain");return
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=256:raise ValueError("Invalid request size.")
                req=json.loads(self.rfile.read(n));value=session.action(req["action"])
                body=json.dumps(value,allow_nan=False).encode()
                self.respond(200,body,"application/json")
            except (ValueError,KeyError,TypeError):self.respond(400,b"Invalid action","text/plain")
        def log_message(self,*args):pass
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--port",type=int,default=8765)
    p.add_argument("--replay",type=Path,help="Local BNCI 2a MAT file; first task run.")
    p.add_argument("--classical",default="reports/v0.8.0/local_profiles.json")
    p.add_argument("--hybrid",default="reports/v0.9.0");p.add_argument("--profile",type=int,default=1)
    p.add_argument("--consent-replay",action="store_true")
    gate=p.add_mutually_exclusive_group()
    gate.add_argument("--preserve-v08-gate",action="store_true",help="Retained for compatibility; conservative is now default.")
    gate.add_argument("--experimental-gate",action="store_true",help="Opt into the v0.9 experimental command policy.")
    a=p.parse_args();torch.set_num_threads(1)
    raw=None
    if a.replay:
        if not a.consent_replay:p.error("Explicit --consent-replay is required for recorded EEG.")
        _,x,*_=next(runs(a.replay,"a"));raw=x[:,A_IX].T.astype(np.float32)
        decoder=HybridStream(*load_hybrid_profile(a.classical,a.hybrid,a.profile),consent=True,
                             preserve_v08_gate=not a.experimental_gate)
    else:decoder=synthetic_decoder()
    session=DashboardSession(decoder,raw)
    http=server_for(session,a.port)
    print(f"NeuroAI dashboard: http://127.0.0.1:{http.server_port}/ ({session.mode})",flush=True)
    try:http.serve_forever()
    except KeyboardInterrupt:pass
    finally:session.decoder.stop();http.server_close()

if __name__=="__main__":main()
