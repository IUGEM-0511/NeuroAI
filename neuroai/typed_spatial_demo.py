"""Real physical 3-EOG type-specific spatial transfer on Kobler demo.

No motion imagery; labels are instructed ocular cues. Explicitly uses the
actual measured alternate left central contrast because FC3 is absent.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from . import identifiable_calibration_demo as source, typed_calibration_demo as confdemo, ocular_correction as oc, typed_ocular as to, physio_ocular as po, identifiable_ocular as io, spatial_ocular as so, ocular_event_data as data
from .delayed_intent_benchmark import lock
NAMES=tuple("FC5" if n=="FC3" else n for n in data.NAMES if n not in ("Fp1","Fp2")) # actual Fpz instead
NAMES=("Fpz","AF7","AF8",*NAMES)
FS=200
POLICY=dict(source=source.POLICY,montage=NAMES,partitions="same chronological whole-trial fit/tune/confirm partitions as typed cue confidence demo, test only after freeze",
    local="C3 minus mean of measured FC1, FC5, C5, C1, CP3 (FC3 absent); C4 minus mean of FC4, C2, C6, CP4. Different left contrast versus MI study; not a clinical safety measure.",
    transfer="per-type lagged physical EOG; full observed-window EOG envelope mask, tuned and confirmed electrode gains; cue labels not exact event timestamps; independent type confidence gates, raw fallback, same spectral and energy budgets; fixed and pooled same eligible history",
    scope="one person, separate instructed calibration and evaluation, no optical, no motor-imagery inference; coupling proxy not clean neural truth")
def local():
    a=np.zeros((2,len(NAMES)))
    for i,(c,ns) in enumerate((("C3",("FC1","FC5","C5","C1","CP3")),("C4",("FC4","C2","C6","CP4")))):
        a[i,NAMES.index(c)]=1
        for n in ns:a[i,NAMES.index(n)]=-1/len(ns)
    return a
def record(root,kind):
    import h5py
    stem=f"demo_{kind}set";file=source.verified(root/f"{stem}.set");wave=source.verified(root/f"{stem}.fdt");bad=source.verified(root/f"{stem}_badepochs.mat")
    with h5py.File(file) as f:
        a=f["EEG"]
        def val(ref):return f[ref][()].ravel()
        def names(field):return ["".join(map(chr,val(r))) for r in field[()].ravel()]
        fs=int(a["srate"][0,0]);n=int(a["pnts"][0,0]);c=int(a["nbchan"][0,0])
        ch=names(a["chanlocs"]["labels"]);typ=names(a["event"]["type"]);lat=[int(val(r)[0])-1 for r in a["event"]["latency"][()].ravel()];dur=[int(val(r)[0]) for r in a["event"]["duration"][()].ravel()]
    if fs!=FS or len(ch)!=c or wave.stat().st_size!=4*n*c:raise ValueError("EEGLAB format")
    ch=["FCz" if k=="Fcz" else k for k in ch]
    # P1/Pz/P2/POz, frontal, motor: all physically recorded.
    if not set(NAMES).issubset(ch):raise ValueError("Explicit alternate montage missing")
    a=np.memmap(wave,dtype="<f4",mode="r",shape=(n,c));x=np.asarray(a[:,[ch.index(k) for k in NAMES]],float).T
    e=np.asarray(a[:,[ch.index(k) for k in ("EOGL1","EOGL2","EOGL3","EOGR1","EOGR2","EOGR3")]],float).T
    e=np.stack([e[3]-e[0],((e[4]-e[5])+(e[1]-e[2]))/2,e.mean(0)])
    tr=[(int(k),i,d) for k,i,d in zip(typ,lat,dur,strict=True) if k in ("1","2","3","4")];bad=loadmat(bad)["rej_mask"].ravel().astype(bool)
    if len(tr)!=len(bad):raise ValueError("QC mask")
    rows=[]
    for t,((k,i,d),reject) in enumerate(zip(tr,bad,strict=True)):
        if reject:continue
        if d<9*fs or i+9*fs>n:raise ValueError("Cue interval")
        ix=i+np.arange(1,9)*fs;xx=oc.windows(x,ix,fs);ee=oc.windows(e,ix,fs)
        rows.append((t,k,dict(x=xx,e=ee,opt=np.full(8,confdemo.MAPPING[k]),y=np.zeros(8,int),mask=to.eog_mask(ee,fs))))
    return rows
def combine(rows):return {k:np.concatenate([v[2][k] for v in rows]) for k in rows[0][2]}
def run(root,out):
    out.mkdir(parents=True,exist_ok=True);lock(out/"typed-spatial-demo-protocol.json",POLICY)
    train=record(root,"train");f,t,c=map(combine,source.split(train))
    confidence=to.TypeConfidence().fit(*[(io.eye_features(r["e"],FS),r["opt"]) for r in (f,t,c)])
    experts={k:to.Transfer(FS,NAMES).fit(f,t,c,k) for k in (0,1,2,3)}
    q=(f["opt"]>0)&oc.valid(f["x"],f["e"]);fixed=po.AdaptiveOcular.fit_regression(f["x"][q],f["e"][q],FS,True)
    lock(out/"typed-spatial-demo-history.json",dict(confidence=confidence.metadata,transfer={k:v.meta for k,v in experts.items()},fixed_ready=fixed.coef is not None))
    r=combine(record(root,"test"));x,e=r["x"],r["e"];q=oc.valid(x,e);p,_=confidence.choose(io.eye_features(e,FS));p[~q]=0
    lap=local();basis=io.rhythm_basis(FS);arms=dict(raw=x.copy(),fixed=so.fixed(fixed,x,e),pooled=x.copy(),typed=x.copy());hist={k:[] for k in io.KEYS};counts={}
    for k,expert in experts.items():
        use=q&(p>0 if k==0 else p==k)
        if not expert.meta.get("ready"):use[:]=False
        counts[str(k)]=int(use.sum())
        if not use.any():continue
        d=expert.delta(x[use],e[use],r["mask"][use]);d,stats=io.bounded(x[use],d,FS,lap,basis)
        arms["pooled" if k==0 else "typed"][use]=x[use]-d
        for j,v in stats.items():hist[j].extend(v.tolist())
    ant=np.array([n in ("Fpz","AF7","AF8","F3","F4","Fz") for n in NAMES]);motor=np.array([n in so.MOTOR or n=="FC5" for n in NAMES])
    res=dict(windows=len(x),valid=int(q.sum()),type_active=counts,confidence=confidence.audit(io.eye_features(e,FS),r["opt"]),groups={},maxima={k:max(v,default=0.) for k,v in hist.items()})
    for k in range(4):
        use=q&(r["opt"]==k);vals={}
        for arm,z in arms.items():
            d=x[use]-z[use];en=np.sum(oc.center(x[use])**2,(1,2));xx=x[use]
            if not use.any():vals[arm]=None;continue
            xc=np.einsum("lc,nct->nlt",lap,xx);dc=np.einsum("lc,nct->nlt",lap,d)
            vals[arm]=dict(anterior_coupling=float(np.median(so.coupling(z[use],e[use],FS,ant))),motor_coupling=float(np.median(so.coupling(z[use],e[use],FS,motor))),energy=float(np.median(np.sum(d*d,(1,2))/np.maximum(en,1e-12))),local_mu_delta=float(np.max(po.band_delta(xc,dc,FS,8,13,False))),local_beta_delta=float(np.max(po.band_delta(xc,dc,FS,13,30,False))))
        res["groups"][str(k)]=dict(windows=int(use.sum()),arms=vals)
    lock(out/"typed-spatial-demo-held.json",res);print("SPATIAL DEMO",res,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--report",type=Path,default=Path("reports/v6.0.0"));a=p.parse_args();run(a.source,a.report)
