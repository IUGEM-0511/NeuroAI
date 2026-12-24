"""Independent optical gaze + real hand-cursor movement replay.

NEMAR on009152 v1.0.0: not imagery, not physical EOG and no blink events.
Task-loop gaze values are aligned using actual paired EEG hardware triggers;
the first logged sample after each trigger is only an approximate anchor.
No assumption about EyeTimeTag units. Left gaze predicts, right gaze audits.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from . import spatial_ocular as so, ocular_correction as oc, physio_ocular as po
from .spatial_ocular_benchmark import manifest,fetch,ROOT
from .delayed_intent_benchmark import lock
DS="on009152";VER="v1.0.0";PEOPLE=(24,27,13,33)
SPATIAL_MONTAGE=("Fp1","Fp2","Fpz","F3","Fz","F4",*(c for c in so.MOTOR if c!="FCz"),"P3","Pz","P4","O1","Oz","O2")
POLICY=dict(dataset=DS,version=VER,people=PEOPLE,selection="two initial size-selected subjects (24,27) for exploratory QC; revised optical QC and fixed anatomical montage before two new smallest single-EDF subjects (13,33). Initial exploratory measurements archived, not used as confirmed data.",
    literature_doi="10.82901/nemar.on009152",montage=SPATIAL_MONTAGE,fit_blocks=[1,2],validation_blocks=[3],test_blocks=[7,8,9],unused_blocks=[4,5,6],
    alignment="verify all nine behavioral blocks' matched ordered hardware trigger codes and target/go hardware intervals <= 10 ms; use actual EDF hardware markers, first task-loop sample after each trigger as approximate anchor; piecewise within-trial linear clock; no EyeTimeTag interpretations; reject nonmonotonic, missing, >60 ms gap, or uncovered windows; reject gaze coordinate magnitude >4096 px and missing/nonpositive pupil area; display dimensions TBD, numeric invalid-value guard not a precise screen boundary",
    windows="1 s pre-target stationary proxy, 1 s late preview before go, 1 s spanning go -0.25 to +0.75 only if full tracked coverage; optical left gaze for nuisance, right eye for held optical audit; simultaneous measured cursor and gaze displacement, not motor imagery or true eye-only calibration",
    fit="historical pre-target low cursor excursion <= 10 px; high gaze >= historical median/75th quantile and low gaze below median; optical units standardized by historical robust scale, never physical EOG units; no direction or device commands")
def table(f,delimiter):
    with f.open(encoding="utf-8-sig") as g:return list(csv.DictReader(g,delimiter=delimiter))
def number(s):
    try:return float(s)
    except (TypeError,ValueError):return np.nan
def trajectory(a,t,grid):
    """Interpolate only within observed samples, never extrapolate."""
    if len(t)<3 or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or grid[0]<t[0] or grid[-1]>t[-1]:return None
    b=np.asarray(a,float)
    ok=np.isfinite(b).all(1)
    if ok.sum()<3:return None
    t=t[ok];b=b[ok]
    if grid[0]<t[0] or grid[-1]>t[-1]:return None
    i=max(0,np.searchsorted(t,grid[0])-1);j=min(len(t),np.searchsorted(t,grid[-1])+1)
    if np.diff(t[i:j]).max(initial=0)>.060:return None
    return np.stack([np.interp(grid,t,b[:,i]) for i in range(b.shape[1])])
def optical_qc(values,pupils):
    """Invalidate implausible coordinates and absent/nonpositive pupils.
    Do not turn invalid readings into apparently huge eye motion."""
    z=np.asarray(values,float).copy();p=np.asarray(pupils,float)
    if z.ndim!=2 or z.shape[1]!=6 or p.shape!=(len(z),2):raise ValueError("Optical sample shape")
    for j in (0,1):
        bad=(~np.isfinite(p[:,j]))|(p[:,j]<=0)|(np.abs(z[:,2*j:2*j+2])>4096).any(1)
        z[bad,2*j:2*j+2]=np.nan
    return z
def excursion(x):return float(np.linalg.norm(np.ptp(x,axis=1)))
def source(p,prepare,blocks):
    import mne
    m=manifest(DS,VER,prepare);sid=f"sub-{p:02d}"
    participants=table(fetch(DS,VER,m,"participants.tsv",prepare),"\t");info=next(v for v in participants if v["participant_id"]==sid)
    if info.get("Notes","").strip():raise ValueError("Excluded or flagged participant")
    # One EDF selected before outcomes by manifest size; no silent segment concatenation.
    files=[a for a in m if a.startswith(sid+"/eeg/") and a.endswith(".edf")]
    if len(files)!=1:raise ValueError("Recording segment policy")
    f=fetch(DS,VER,m,files[0],prepare);raw=mne.io.read_raw_edf(f,verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"])
        if fs!=1000:raise ValueError("EEG clock")
        # Explicitly exclude non-electrode placeholders, reference and EMG.
        names=SPATIAL_MONTAGE
        if not all(c in raw.ch_names for c in names):raise ValueError("Fixed anatomical montage missing")
        so.laplacian(names)
        beh=[];keys=[files[0],"participants.tsv"]
        for k in range(1,10):
            path=f"{sid}/beh/{sid}_task-cmt_acq-block_run-{k:02d}_beh.tsv";keys.append(path)
            a=table(fetch(DS,VER,m,path,prepare),"\t")
            if len(a)!=42 or [int(v["trial"]) for v in a]!=list(range(1,43)):raise ValueError("Behavior trial sequence")
            beh.extend((k,v) for v in a)
        ann=raw.annotations;code=np.array([int(z.split()[-1]) for z in ann.description])
        expected=np.array([[int(v["TargetTrigCode"]),int(v["GoTrigCode"])] for _,v in beh]).ravel()
        if not np.array_equal(code,expected):raise ValueError("Trigger codes mismatch")
        t=np.asarray(ann.onset).reshape(-1,2)
        hw=np.asarray([[float(v["TargetTrigHW"]),float(v["GoTrigHW"])] for _,v in beh])
        timing=np.abs(np.diff(t,axis=1)-np.diff(hw,axis=1))
        if np.max(timing)>.010:raise ValueError("Hardware interval mismatch")
        out=[];reject=0;attempted=0;marker_residual=[]
        for block in blocks:
            path=f"sourcedata/cursor_and_eyetracking/{sid}/beh/{sid}_task-cmt_acq-block_run-{block:02d}_samples.csv";keys.append(path)
            z=table(fetch(DS,VER,m,path,prepare),",");groups={}
            for v in z:groups.setdefault(int(v["trial"]),[]).append(v)
            if set(groups)!=set(range(1,43)):raise ValueError("Sample trial sequence")
            for j in range(42):
                i=(block-1)*42+j;_,b=beh[i];a=groups[j+1]
                marks=[(int(v["EEGTrigger"]),float(v["Time_s"])) for v in a if int(v["EEGTrigger"])!=0]
                if len(marks)!=2 or [v[0] for v in marks]!=expected[2*i:2*i+2].tolist():raise ValueError("Task marker mismatch")
                t0,t1=t[i];s0,s1=[v[1] for v in marks];scale=(t1-t0)/(s1-s0)
                if not .98<=scale<=1.02:continue
                marker_residual.append(abs((s1-s0)-(t1-t0)))
                tc=t0+(np.array([float(v["Time_s"]) for v in a])-s0)*scale
                # Use actual aligned EEG samples; no access beyond completed window.
                vals=np.array([[number(v[k]) for k in ("LeftX","LeftY","RightX","RightY","MouseX","MouseY")] for v in a])
                pupils=np.array([[number(v[k]) for k in ("PupilAreaLeft_mm2","PupilAreaRight_mm2")] for v in a])
                vals=optical_qc(vals,pupils)
                for phase,st in (("pre",t0-1.05),("preview",t1-1.05),("go",t1-.25)):
                    attempted+=1;start=int(round(st*fs));grid=(start+np.arange(fs))/fs
                    g=[trajectory(vals[:,k:k+2],tc,grid) for k in (0,2,4)]
                    if any(w is None for w in g) or start<0 or start+fs>raw.n_times:reject+=1;continue
                    x=raw.get_data(picks=list(names),start=start,stop=start+fs)*1e6
                    out.append(dict(x=x,left=g[0],right=g[1],cursor=g[2],block=block,trial=i,phase=phase,start=start,gaze=excursion(g[1]),mouse=excursion(g[2])))
        if not out:raise ValueError("No aligned windows")
    finally:raw.close()
    r={k:np.asarray([v[k] for v in out]) for k in out[0]}
    return r,names,fs,dict(source={k:m[k]["checksum"] for k in keys},trigger_pairs=len(beh),max_hardware_alignment_error_ms=float(np.max(timing)*1000),max_loop_marker_interval_error_ms=float(max(marker_residual)*1000),attempted=attempted,rejected=reject,aligned=len(out))
def select(r,q):return {k:v[q] for k,v in r.items()}
def run_subject(p,out,prepare):
    r,names,fs,origin=source(p,prepare,(1,2,3))
    fit=(r["block"]<=2)&(r["phase"]=="pre")&(r["mouse"]<=10)
    check=(r["block"]==3)&(r["phase"]=="pre")&(r["mouse"]<=10)
    if fit.sum()<2 or check.sum()<2:raise ValueError("Insufficient stationary optical history for even a diagnostic")
    # Historical scale converts pixel coordinates to a numeric proxy (not µV).
    scale=np.maximum(np.median(np.std(r["left"][fit],axis=2),axis=0),1)
    left=r["left"]/scale[None,:,None]*10
    burden=r["gaze"];cut=float(max(30,np.quantile(burden[fit],.75)));lo=float(np.median(burden[fit]))
    # Relax no cut after observing held outcomes: model high/low fit only historical.
    hi_fit=fit&(burden>=np.quantile(burden[fit],.5));hi_check=check&(burden>=np.quantile(burden[fit],.5));low=fit&(burden<np.quantile(burden[fit],.5))
    model=so.SpatialOcular(names,fs).fit(r["x"][hi_fit],left[hi_fit],r["x"][hi_check],left[hi_check],left[low])
    motion_cut=float(max(20,np.quantile(r["mouse"][fit],.95)))
    metadata=dict(**origin,fit=int(fit.sum()),validation=int(check.sum()),fit_valid=model.fit_n,validation_valid=model.validation_n,scale=scale.tolist(),gaze_cut=cut,motion_cut=motion_cut,reliability=model.reliability.tolist(),names=list(names))
    lock(out/f"gaze-{p}-history.json",metadata)
    h,nn,ff,held_source=source(p,prepare,(7,8,9))
    if nn!=names or ff!=fs:raise ValueError("Held montage/clock")
    ep=h["left"]/scale[None,:,None]*10;audit_e=h["right"]/scale[None,:,None]*10
    aa={k:[] for k in so.ARMS};logs={k:[] for k in so.ARMS};stats=[];oks=[]
    ant=model.prior==1;center=model.prior<=.4
    for i in range(0,len(ep),32):
        x=h["x"][i:i+32];e=ep[i:i+32];right_a=audit_e[i:i+32]
        arms,ok,s=model.apply(x,e);oks.extend(ok.tolist());stats.append(s)
        for k,v in arms.items():
            logs[k].append(so.local_log_power(v,names,fs))
            u=np.full((len(v),2),np.nan)
            if ok.any():
                u[ok,0]=so.coupling(v[ok],right_a[ok],fs,ant);u[ok,1]=so.coupling(v[ok],right_a[ok],fs,center)
            aa[k].append(u)
    aa={k:np.concatenate(v) for k,v in aa.items()};logs={k:np.concatenate(v) for k,v in logs.items()};s={k:np.concatenate([x[k] for x in stats]) for k in stats[0]};ok=np.array(oks)
    simultaneous=(h["phase"]=="go")&(h["mouse"]>=motion_cut)&(h["gaze"]>=cut);low_gaze=(h["phase"]=="go")&(h["mouse"]>=motion_cut)&(h["gaze"]<cut)
    group={}
    for typ,mask in (("simultaneous_high_gaze_motion",simultaneous),("low_gaze_motion",low_gaze),("stationary_pre", (h["phase"]=="pre")&(h["mouse"]<=10))):
        good=mask&ok
        c={k:[float(np.nanmedian(v[good,j])) if np.isfinite(v[good,j]).any() else None for j in range(2)] for k,v in aa.items()}
        # Measured local spectral change relative to a same-trial pre-target baseline.
        delta={k:[] for k in so.ARMS}
        for idx in np.flatnonzero(good&(h["phase"]=="go")):
            z=np.flatnonzero((h["trial"]==h["trial"][idx])&(h["phase"]=="pre")&ok)
            if len(z)!=1:continue
            for k in so.ARMS:delta[k].append(logs[k][idx]-logs[k][z[0]])
        signs={}
        for k,a in delta.items():
            v=np.asarray(a);raw=np.asarray(delta["raw"]);sel=np.abs(raw)>.15
            signs[k]=dict(n=len(a),median=np.median(v,axis=0).tolist() if len(a) else None,sign_n=int(sel.sum()),retained=int((sel&(np.sign(v)==np.sign(raw))).sum()),abs_deviation=float(np.mean(np.abs(v-raw))) if len(a) else None)
        group[typ]=dict(aligned=int(mask.sum()),correctable=int(good.sum()),coupling_ant_central=c,local_log_change=signs)
    maxima={k:float(np.nanmax(s[k])) if ok.any() else None for k in ("mu","beta","lap_mu","lap_beta","energy")}
    bad=int(((s["mu"]>.100000001)|(s["beta"]>.075000001)|(s["lap_mu"]>.100000001)|(s["lap_beta"]>.075000001)|(s["energy"]>.250000001))[ok].sum())
    result=dict(aligned=len(ok),correctable=int(ok.sum()),groups=group,maxima=maxima,bound_fail=bad,held_source=held_source)
    lock(out/f"gaze-{p}-held.json",result)
    print("HELD GAZE",p,"aligned",len(ok),"correctable",int(ok.sum()),"simultaneous",group["simultaneous_high_gaze_motion"],flush=True)
    # Retain aligned derived metrics only, not optical coordinates/raw signals.
    cache=ROOT/"features";cache.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache/f"gaze-{p}-held.npz",**{k:h[k] for k in ("block","trial","phase","start","gaze","mouse")},valid=ok,**{f"{k}_log":v for k,v in logs.items()},**{f"{k}_coupling":v for k,v in aa.items()},**s)
def observe_raw(out,p,prepare=False):
    """Secondary descriptive audit on locked held waveforms even if no
    correction is authorized. Never use its results to choose a model."""
    import json
    hist=json.loads((out/f"gaze-{p}-history.json").read_text())
    h,names,fs,source_meta=source(p,prepare,(7,8,9))
    held=json.loads((out/f"gaze-{p}-held.json").read_text())
    if source_meta!=held["held_source"] or list(names)!=hist["names"]:raise ValueError("Held source changed")
    scale=np.asarray(hist["scale"])
    left=h["left"]/scale[None,:,None]*10;right=h["right"]/scale[None,:,None]*10
    q=oc.valid(h["x"],left)&oc.valid(h["x"],right)
    prior=so.topology(names);ant=prior==1;central=prior<=.4
    scores=np.full((len(q),2),np.nan);z=so.local_log_power(h["x"],names,fs)
    if q.any():
        scores[q,0]=so.coupling(h["x"][q],right[q],fs,ant);scores[q,1]=so.coupling(h["x"][q],right[q],fs,central)
    high=(h["phase"]=="go")&(h["mouse"]>=hist["motion_cut"])&(h["gaze"]>=hist["gaze_cut"])
    low=(h["phase"]=="go")&(h["mouse"]>=hist["motion_cut"])&(h["gaze"]<hist["gaze_cut"])
    groups={}
    for name,m in (("simultaneous_high",high),("motion_low_gaze",low)):
        valid=q&m;delta=[]
        for j in np.flatnonzero(valid):
            pre=np.flatnonzero((h["phase"]=="pre")&(h["trial"]==h["trial"][j])&q)
            if len(pre)==1:delta.append(z[j]-z[pre[0]])
        groups[name]=dict(optically_aligned=int(m.sum()),valid_raw=int(valid.sum()),coupling_ant_central=np.median(scores[valid],axis=0).tolist() if valid.any() else None,
          trial_baseline_pairs=len(delta),local_delta_median=np.median(delta,0).tolist() if delta else None)
    lock(out/f"gaze-{p}-raw-observation.json",dict(groups=groups,valid_raw=int(q.sum()),aligned=len(q),secondary_descriptive=True))
    print("RAW OBSERVATION",p,groups,flush=True)
def run(out,prepare=False,people=None):
    out.mkdir(parents=True,exist_ok=True);lock(out/"gaze-protocol.json",POLICY)
    for p in PEOPLE:
        if not people or p in people:run_subject(p,out,prepare)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.8.0"));p.add_argument("--prepare",action="store_true");p.add_argument("--people",type=int,nargs="+");p.add_argument("--raw-observation",action="store_true");a=p.parse_args();
    if a.raw_observation:
        for person in a.people or PEOPLE:observe_raw(a.report,person,a.prepare)
    else:run(a.report,a.prepare,a.people)
