"""Secondary controlled additive challenge using recorded EEG/EOG only.

An earlier low-EOG hand window is the observed reference (not clean neural
ground truth); add a matched distinct held ocular-calibration low-frequency
EEG/EOG donor. The actual injected waveform is known, independent of
the fitted regression. This is NOT naturally simultaneous brain activity.
"""
import argparse
from pathlib import Path
import numpy as np
from . import spatial_ocular as so,ocular_correction as oc,physio_ocular as po
from .spatial_ocular_benchmark import a2_record,train_calibration,A2
from .delayed_intent_benchmark import lock
POLICY=dict(kind="secondary controlled additive replay, not natural simultaneous observation",people=A2,
    fit="unchanged historical day1 calibration; no parameter changes after day2",
    test="first up to 100 valid low-load hand windows and distinct high-load instructed ocular windows of held day2 in recording order; add 8 Hz lowpass actual donor EEG and its recorded physical EOG, cap introduced centered EEG energy to 15%; common post-mix validity mask",
    metric="waveform normalized L2 error relative to the recorded low-EOG reference (not source truth); full CAR and local Laplacian, no direction policy or optimization")
def run(out,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"injection-protocol.json",POLICY)
    for p in A2:
        h,names,fs,sha=a2_record(p,1,prepare);model=train_calibration(h,names,fs);del h
        r,n,ff,held=a2_record(p,2,prepare)
        if n!=names or ff!=fs:raise ValueError("Held montage changed")
        q=oc.valid(r["x"],r["e"]);load=np.full(len(q),np.nan);load[q]=po.rms_log(r["e"][q],fs)
        low=np.flatnonzero(q&(r["kind"]=="hand")&(load<=model.base.low))
        high=np.flatnonzero(q&(r["kind"]=="ocular")&(load>=model.base.high))
        k=min(100,len(low),len(high));low=low[:k];high=high[:k]
        clean=r["x"][low];e=r["e"][low]
        nuisance=oc.predictor(r["x"][high],fs);donor=oc.center(r["e"][high])
        en=so.centered_energy(clean);energy=np.sum(nuisance*nuisance,axis=(1,2));g=np.minimum(1,np.sqrt(.15*en/np.maximum(energy,1e-12)))
        mixed=clean+nuisance*g[:,None,None];ee=e+donor*g[:,None,None]
        arms,ok,stat=model.apply(mixed,ee);ok&=oc.valid(clean,e)
        vals={}
        for arm,a in arms.items():
            z=a-clean
            # Relative centered waveform error, and local temporal contrasts
            reference=po.car(clean,True);delta=po.car(z,True)
            total=np.sqrt(np.sum(oc.center(delta)**2,axis=(1,2))/np.maximum(so.centered_energy(reference),1e-12))
            lref=np.einsum("lc,nct->nlt",model.lap,clean);ld=np.einsum("lc,nct->nlt",model.lap,z)
            mu=po.band_delta(lref,ld,fs,8,13,False);beta=po.band_delta(lref,ld,fs,13,30,False)
            vals[arm]={name:float(np.median(x[ok])) if ok.any() else None for name,x in (("waveform_error",total),("lap_mu_error",mu),("lap_beta_error",beta))}
        lock(out/f"injection-{p}.json",dict(fit=sha,held=held,distinct_pairs=k,valid=int(ok.sum()),metric=vals))
        print("INJECTION",p,k,int(ok.sum()),vals,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.8.0"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.prepare)
