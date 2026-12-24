"""Independent Kobler EEG/EOG demonstration calibration/evaluation recordings.

Requires optional h5py; consumes the authors' pinned EEGLAB input files, not
their implementation. Trial cues are instructed eye actions, not optical
blink timestamps. This is one person, no motion-imagery decoder.
"""
import argparse,hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score
from . import identifiable_ocular as io, ocular_correction as oc
from .delayed_intent_benchmark import lock
SHA={"demo_testset.fdt":"51f3d5c653c90c18312f0845660af1542b177497","demo_testset.set":"e4a151aed3891db730bd053a9091349571468e0e","demo_trainset.fdt":"1284d546282505385f38c13697a2ee3fe06ef75c","demo_trainset.set":"e1a27c703113910780c829586597645e2aae548e","demo_testset_badepochs.mat":"ae460d517e98ce4240177f948f73eaf437312c63","demo_trainset_badepochs.mat":"eade35031b6d995c6d997cefb3bf3397ee981206"}
POLICY=dict(repository="https://github.com/rkobler/eyeartifactcorrection",commit="2c95b4f46f37670d25399ac0fdd705ae18248b25",doi="10.1016/j.neuroimage.2020.117000",
    scope="one person continuous 200 Hz calibration and separate evaluation; authors' bad-trial mask; 1 rest,2 horizontal,3 vertical,4 instructed blink (not optical blink timing)",
    split="whole usable calibration trials per cue, first half fit, next quarter tune, remainder confirm, separate test recording unopened until frozen",
    label="eye-action cue vs rest; independent physical ocular electrodes; direct HEOG, VEOG, radial EOG derivations; no motor inference or local spatial correction because FC3 absent")
def verified(path):
    h=hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for z in iter(lambda:f.read(2**20),b""):h.update(z)
    if h.hexdigest()!=SHA[path.name]:raise ValueError("Pinned file mismatch")
    return path
def record(root,kind):
    import h5py
    stem=f"demo_{kind}set";file=verified(root/f"{stem}.set");wave=verified(root/f"{stem}.fdt");bad=verified(root/f"{stem}_badepochs.mat")
    with h5py.File(file) as f:
        a=f["EEG"]
        def val(ref):return f[ref][()].ravel()
        def names(field):return ["".join(map(chr,val(r))) for r in field[()].ravel()]
        fs=int(a["srate"][0,0]);n=int(a["pnts"][0,0]);c=int(a["nbchan"][0,0])
        ch=names(a["chanlocs"]["labels"]);typ=names(a["event"]["type"]);lat=[int(val(r)[0])-1 for r in a["event"]["latency"][()].ravel()]
        duration=[int(val(r)[0]) for r in a["event"]["duration"][()].ravel()]
    if fs!=200 or len(ch)!=c or wave.stat().st_size!=4*n*c:raise ValueError("EEGLAB waveform layout")
    data=np.memmap(wave,dtype="<f4",mode="r",shape=(n,c));e=np.asarray(data[:,[ch.index(k) for k in ("EOGL1","EOGL2","EOGL3","EOGR1","EOGR2","EOGR3")]],float).T
    e=np.stack([e[3]-e[0],((e[4]-e[5])+(e[1]-e[2]))/2,e.mean(0)])
    ev=[(int(k),i,d) for k,i,d in zip(typ,lat,duration,strict=True) if k in ("1","2","3","4")];bad=loadmat(bad)["rej_mask"].ravel().astype(bool)
    if len(ev)!=len(bad):raise ValueError("Trial QC mask")
    out=[]
    for t,((k,i,d),reject) in enumerate(zip(ev,bad,strict=True)):
        if reject:continue
        if d<9*fs or i+9*fs>n:raise ValueError("Cue duration")
        w=oc.windows(e,i+np.arange(1,9)*fs,fs);f=io.eye_features(w,fs)
        out.append((t,k,f))
    return out,dict(total_trials=len(ev),retained_trials=len(out))
def split(rows):
    parts=[[],[],[]]
    for k in (1,2,3,4):
        r=[v for v in rows if v[1]==k];a=len(r)//2;b=int(len(r)*.75)
        for dst,src in zip(parts,(r[:a],r[a:b],r[b:])):dst.extend(src)
    return parts
def unpack(rows):
    a=np.concatenate([r[2] for r in rows]);y=np.concatenate([np.full(len(r[2]),int(r[1]!=1)) for r in rows]);k=np.concatenate([np.full(len(r[2]),r[1]) for r in rows])
    return a,y,k
def run(root,out):
    out.mkdir(parents=True,exist_ok=True);lock(out/"demo-protocol.json",POLICY)
    r,src=record(root,"train");f,t,c=split(r)
    a,y,_=unpack(f);b,by,_=unpack(t);d,dy,_=unpack(c)
    m=io.EyeConfidence().fit(a,y).tune(b,by);confirm=m.confirm(d,dy)
    lock(out/"demo-history.json",dict(source=src,fit_trials=len(f),tune_trials=len(t),confirm_trials=len(c),threshold=m.threshold,selection=m.selected,confirmation=confirm))
    h,source=record(root,"test");x,y,k=unpack(h);p=m.score(x);q=np.isfinite(p)
    res=dict(source=source,valid=int(q.sum()),auc=float(roc_auc_score(y[q],p[q])) if len(set(y[q]))==2 else None,threshold_metrics=m.rates(p,y,m.threshold) if m.threshold is not None else None,authorized=bool(confirm and confirm["pass"]),by_cue={str(i):dict(valid=int((q&(k==i)).sum()),accepted=int((q&(k==i)&(p>=m.threshold)).sum()) if m.threshold is not None else None) for i in (1,2,3,4)})
    lock(out/"demo-held.json",res);print("DEMO",res,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--report",type=Path,default=Path("reports/v5.9.0"));a=p.parse_args();run(a.source,a.report)
