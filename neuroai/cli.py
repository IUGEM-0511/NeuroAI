"""Installable v1.0 research CLI; no real actuator, raw EEG upload, or implicit consent."""
import argparse,importlib.util,json,sys,time
from . import __version__

def doctor():
    deps={x:importlib.util.find_spec(x) is not None for x in ("numpy","scipy","sklearn","torch","mne","pylsl")}
    print(json.dumps({"version":__version__,"python":sys.version.split()[0],"dependencies":deps,
                      "hardware_tested":False,"mode":"local research / virtual output"},indent=2))


def add_profiles(p):
    p.add_argument("--classical",default="reports/v0.8.0/local_profiles.json")
    p.add_argument("--hybrid",default="reports/v0.9.0")
    p.add_argument("--profile",type=int,default=1)
    p.add_argument("--consent",action="store_true",help="Explicit permission to process the selected EEG source.")
    p.add_argument("--experimental-gate",action="store_true",help="Opt into the v0.9 experimental command policy.")
    p.add_argument("--seconds",type=float,default=30.)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--version",action="version",version=__version__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("doctor",help="Report installed optional dependencies.")
    sub.add_parser("architecture",help="List existing model families and offline integration contracts.")
    audit=sub.add_parser("integration-audit",help="Run the opt-in synthetic integration contract audit (no hardware).")
    audit.add_argument("--output",required=True,help="Write aggregate and paired synthetic audit results to JSON.")
    audit.add_argument("--historical-dir",help="Optional archived v10.6 experiments directory for full regression comparison.")
    sub.add_parser("phase1-summary",help="Validate and summarize the packaged Phase I evidence register.")
    close=sub.add_parser("phase1-audit",help="Recompute the offline closeout integration audit.")
    close.add_argument("--output",required=True)
    close.add_argument("--historical-dir",help="Optional archived v10.6 experiments directory.")
    close.add_argument("--previous-integration",help="Optional exact archived v10.7 integration JSON.")
    d=sub.add_parser("dashboard",help="Launch local synthetic Signal Lab.");d.add_argument("--port",type=int,default=8765)
    r=sub.add_parser("replay",help="Run the first task run of a local BNCI 2a MAT file; aggregate output only.")
    r.add_argument("file");add_profiles(r)
    l=sub.add_parser("lsl",help="Explicitly selected LSL EEG source; aggregate virtual decisions only.")
    l.add_argument("source_id");add_profiles(l)
    a=p.parse_args()
    if a.command=="doctor":doctor();return
    if a.command=="architecture":
        from .research_architecture import catalog
        print(json.dumps(catalog(),indent=2));return
    if a.command=="integration-audit":
        from pathlib import Path
        from .integration_audit import audit,verify_history
        result=audit()
        if a.historical_dir is not None:result["historical_verification"]=verify_history(a.historical_dir)
        Path(a.output).write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({"paired_cases":result["paired_cases"],"operational_admission":False}));return
    if a.command=="phase1-summary":
        from .phase1_closeout import summary
        print(json.dumps(summary(),indent=2));return
    if a.command=="phase1-audit":
        from pathlib import Path
        from .phase1_closeout import audit
        result=audit(historical_dir=a.historical_dir,previous_integration=a.previous_integration)
        Path(a.output).write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({"indexed_versions":result["summary"]["indexed_versions"],"paired_cases":result["integration"]["paired_cases"],"operational_admission":False}));return
    import torch
    torch.set_num_threads(1)
    if a.command=="dashboard":
        from .dashboard import DashboardSession,server_for,synthetic_decoder
        session=DashboardSession(synthetic_decoder());http=server_for(session,a.port)
        print(f"http://127.0.0.1:{http.server_port}/ (synthetic research demonstration)",flush=True)
        try:http.serve_forever()
        except KeyboardInterrupt:pass
        finally:session.decoder.stop();http.server_close()
        return
    if not a.consent:p.error("Explicit --consent required for EEG processing.")
    import numpy as np
    if not np.isfinite(a.seconds) or not 0<a.seconds<=3600:p.error("Require a positive duration of at most one hour.")
    from .api import InputSpec,ResearchSession,open_lsl_session
    from .command_data import runs,A_IX,RATE,STEP
    count=issued=valid=0
    if a.command=="replay":
        _,raw,*_=next(runs(a.file,"a"));n=min(len(raw),round(a.seconds*RATE))
        with ResearchSession.from_profiles(a.classical,a.hybrid,a.profile,InputSpec(),consent=True,experimental=a.experimental_gate) as s:
            for off in range(0,n,STEP):
                end=min(off+STEP,n)
                out=s.push(raw[off:end][:,A_IX],np.arange(off,end)/RATE)
                count+=len(out);issued+=sum(x.virtual_command is not None for x in out);valid+=sum(x.signal_valid for x in out)
        duration=n/RATE
    else:
        begin=time.monotonic()
        with open_lsl_session(a.source_id,a.classical,a.hybrid,a.profile,consent=True,experimental=a.experimental_gate) as s:
            while time.monotonic()-begin<a.seconds:
                out=s.poll();count+=len(out);issued+=sum(x.virtual_command is not None for x in out);valid+=sum(x.signal_valid for x in out)
        duration=time.monotonic()-begin
    print(json.dumps({"mode":a.command,"duration_seconds":duration,"decoded_windows":count,"valid_windows":valid,
                      "virtual_commands":issued,"policy":"experimental" if a.experimental_gate else "conservative"},indent=2))

if __name__=="__main__":main()
