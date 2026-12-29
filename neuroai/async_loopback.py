"""Local UDP loopback timing exercise; scripted hold, NOT device/network safety."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import socket
import threading
import time
import numpy as np
from .async_authorization import AsyncAuthorization, LocalStop, Challenge, Reply, answer

KEYS=(b"loopback-primary-key",b"loopback-health-key!")

def ms():
    return time.monotonic_ns()//1_000_000

def trial(mode):
    sockets=[];threads=[];errors=[]
    try:
        for _ in range(2):
            remote=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            remote.bind(("127.0.0.1",0));remote.settimeout(.3)
            receiver=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            receiver.bind(("127.0.0.1",0));receiver.setblocking(False)
            sockets.append((remote,receiver))
        def worker(path):
            remote,_=sockets[path]
            try:
                raw,addr=remote.recvfrom(8192)
                c=Challenge(**json.loads(raw))
                # Deliberate fault injections on genuine local IPC. The remote
                # clocks do not appear in payloads or any receiver calculation.
                lag={"fast":2,"moderate":12,"too_late":65,"health_lost":2,"local_release":2}[mode]
                time.sleep(lag/1000)
                if mode=="health_lost" and path==1:return
                r=answer(c,KEYS[path],explicit_hold=True)
                remote.sendto(json.dumps(asdict(r)).encode(),addr)
            except Exception as e:errors.append(type(e).__name__)
        for i in range(2):
            th=threading.Thread(target=worker,args=(i,),daemon=True)
            th.start();threads.append(th)
        local=LocalStop(70) # host scheduler exercise only, not latency target
        start=ms()
        local.observe(start,0,True)
        m=AsyncAuthorization(*KEYS, f"loopback-session-{time.monotonic_ns()}",local,budget=48)
        m.begin(start,"left")
        challenges=m.issue(start,1)
        for i,c in enumerate(challenges):
            remote,receiver=sockets[i]
            receiver.sendto(json.dumps(asdict(c)).encode(),remote.getsockname())
        arrival=[None,None];seq=0
        while ms()-start<40:
            now=ms();pr=[];hr=[]
            for i,(_,receiver) in enumerate(sockets):
                try:
                    wire,_=receiver.recvfrom(8192)
                    r=json.loads(wire)
                    reply=Reply(Challenge(**r["challenge"]),r["tag"])
                    (pr if i==0 else hr).append(reply)
                    arrival[i]=now-start
                except BlockingIOError:pass
            m.receive(now,pr,hr)
            if now>local.last:
                seq+=1;local.observe(now,seq,not(mode=="local_release" and now-start>=20))
            time.sleep(.001)
        now=ms()
        output=m.virtual_frame(now,1,now,predicted="left",quality_ok=True,revision_clear=True)
        return dict(output=output,receipt_ms=arrival,frame_ms=now-start,reason=m.reason)
    finally:
        for th in threads:th.join(.4)
        for pair in sockets:
            for s in pair:s.close()
        if errors:raise RuntimeError("loopback worker: "+",".join(errors))

def run(n):
    result={}
    for mode in ("fast","moderate","too_late","health_lost","local_release"):
        r=[trial(mode) for _ in range(n)]
        receipt=[v for row in r for v in row["receipt_ms"] if v is not None]
        result[mode]=dict(trials=n,output_count=sum(z["output"] for z in r),
            receipt_p50_ms=float(np.median(receipt)) if receipt else None,
            receipt_p95_ms=float(np.quantile(receipt,.95)) if receipt else None,
            frame_p95_ms=float(np.quantile([z["frame_ms"] for z in r],.95)),details=r)
    return dict(scope="host UDP loopback, scripted delays/hold, not external network or device",modes=result,operational=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--trials",type=int,default=20);a=p.parse_args()
    if a.trials<1:raise ValueError("trials")
    a.output.write_text(json.dumps(run(a.trials),indent=2)+"\n")
