"""Frozen chronological BNCI 2a / Eye-BCI spatial correction experiment.

Uses new non-overlapping 1s audit windows; metrics are not commensurate with
v5.7 overlapping command episodes. All routing is diagnostic; live policy
is unchanged. Public code only, all measurements retained privately.
"""
import argparse,csv,hashlib,json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from . import spatial_ocular as so, ocular_correction as oc, physio_ocular as po
from .delayed_intent_benchmark import lock
from .cognitive_safety_data import BNCI_CHANNELS
ROOT=Path("data/spatial_v58")
A2=(1,2,3,5,6,7,8,9)
EYE=(4,5)
POLICY=dict(version="5.8.0",a2=A2,eye=EYE,windows="completed disjoint 1 s; true calibration plus cue-relative baseline, imagery, post-cue when available",
    partition="2a day1 true ocular first 40% fit / next 30% validation, historical rest reference first 70%; final 30% calibration reserved for risk selection and hold; first 3 MI runs fit classifiers and witness; 4th select, 5th/6th independently confirm; day2 hold. Eye session0 pre-cue high-EOG proxy split, first 20 imagery trials fit/next 20 select, separate session1 confirm, session2 hold. Eye is not eye-only calibration.",
    routing="all combinations of low/high EOG load raw/fixed/dynamic/protected/spatial; select using raw comparator only, no reduced class correct or raised false-positive/incorrect trial counts, require strict gain, independent hold and measured witness distortion <= raw + 0.05 log-power units; fall back raw. No runtime promotion.",
    ground_truth="cue class not unobserved intention onset; low-EOG historical trajectories reference proxy, not neural source truth; EOG never direction feature. No published private measurements.")
def sha_file(path,rec):
    h=hashlib.sha1() if rec["checksum_algorithm"]=="git" else hashlib.new(rec["checksum_algorithm"])
    if rec["checksum_algorithm"]=="git":h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    if path.stat().st_size!=rec["size"] or h.hexdigest()!=rec["checksum"]:raise ValueError("Source hash mismatch")
    return rec["checksum"]
def manifest(ds,version,prepare):
    root=ROOT/ds;root.mkdir(parents=True,exist_ok=True);f=root/"manifest.json"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        with urlopen(f"https://data.nemar.org/{ds}/{version}/manifest.json",timeout=60) as r:f.write_bytes(r.read())
    return {r["path"]:r for r in json.loads(f.read_text())}
def fetch(ds,version,m,path,prepare):
    r=m[path];f=ROOT/ds/"raw"/path
    if r["bytes_url"]!=f"https://data.nemar.org/{ds}/{version}/{path}":raise ValueError("Unpinned URL")
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        import shutil
        f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(f.suffix+".part")
        with urlopen(r["bytes_url"],timeout=180) as z,tmp.open("wb") as o:shutil.copyfileobj(z,o,2**20)
        sha_file(tmp,r);tmp.replace(f)
    sha_file(f,r);return f
def rows(x,e,fs,start,y,kind,trial,phase,run):
    start=np.asarray(start,int);n=len(start)
    if any(len(a)!=n for a in (y,kind,trial,phase)):raise ValueError("Label clock")
    return dict(x=oc.windows(x,start,fs),e=oc.windows(e,start,fs),y=np.asarray(y,int),kind=np.asarray(kind),trial=np.asarray(trial,int),phase=np.asarray(phase,int),run=np.full(n,run),start=start)
def merge(r):
    return {k:np.concatenate([a[k] for a in r]) for k in r[0]}
def subset(r,q):return {k:v[q] for k,v in r.items()}
def a2_record(p,day,prepare=False):
    ds="nm000139";ver="v1.0.1";m=manifest(ds,ver,prepare)
    path=f"sourcedata/A{p:02d}{'T' if day==1 else 'E'}.mat"
    f=fetch(ds,ver,m,path,prepare)
    ch=fetch(ds,ver,m,"sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_channels.tsv",prepare)
    with ch.open(encoding="utf-8-sig") as g:
        if tuple(r["name"] for r in csv.DictReader(g,delimiter="\t"))!=BNCI_CHANNELS:raise ValueError("Montage")
    b=loadmat(f,squeeze_me=True,struct_as_record=False)["data"]
    if len(b)!=9:raise ValueError("Expected 3 calibration and 6 MI runs")
    out=[]
    for i,a in enumerate(b):
        fs=int(a.fs);x=a.X[:,:22].T;e=a.X[:,22:].T
        if fs!=250 or a.X.shape[1]!=25 or tuple(a.classes)!=("left hand","right hand","feet","tongue"):raise ValueError("Source format")
        if i<3:
            if len(np.atleast_1d(a.trial))!=0 or len(np.atleast_1d(a.y))!=0:raise ValueError("Unexpected calibration labels")
            s=np.arange(fs,len(a.X)-2*fs+1,fs);n=len(s)
            out.append(rows(x,e,fs,s,np.zeros(n,int),np.repeat(("eo","ec","ocular")[i],n),-np.arange(1,n+1)-10000*i,np.full(n,-99),i));continue
        ts=np.asarray(a.trial,int)-1;ys=np.asarray(a.y,int)
        if len(ts)!=48 or len(ys)!=48 or set(ys)!={1,2,3,4} or any((ys==k).sum()!=12 for k in (1,2,3,4)) or np.any(np.diff(ts)<6*fs):raise ValueError("Cue labels")
        s=[];y=[];kind=[];t=[];ph=[]
        for j,(start,label) in enumerate(zip(ts,ys,strict=True)):
            cue=start+2*fs;end=ts[j+1] if j+1<len(ts) else x.shape[1]
            for k in range(-2,6):
                q=cue+k*fs
                if q<0 or q+fs>min(end,x.shape[1]):continue
                s.append(q);y.append(0 if k<0 else label if k<4 else -1);kind.append("cue_off" if k<0 else ("hand" if label<3 else ("feet" if label==3 else "tongue")) if k<4 else "post");t.append(i*100+j);ph.append(k)
        out.append(rows(x,e,fs,s,y,kind,t,ph,i))
    return merge(out),tuple(BNCI_CHANNELS),250,m[path]["checksum"]

def eye_record(p,day,prepare):
    import mne
    ds="nm000265";ver="v1.0.1";m=manifest(ds,ver,prepare)
    stem=f"sub-{p}/ses-{day}/eeg/sub-{p}_ses-{day}_task-imagery_run-0"
    paths={k:fetch(ds,ver,m,stem+k,prepare) for k in ("_eeg.bdf","_events.tsv","_channels.tsv","_eeg.json")}
    with paths["_channels.tsv"].open(encoding="utf-8-sig") as f:typ={a["name"]:a["type"] for a in csv.DictReader(f,delimiter="\t")}
    names=tuple(c for c,t in typ.items() if t=="EEG")
    if typ.get("HEO")!="EOG":raise ValueError("Physical HEO missing")
    with paths["_events.tsv"].open(encoding="utf-8-sig") as f:events=list(csv.DictReader(f,delimiter="\t"))
    ts=np.array([int(a["sample"]) for a in events]);ys=np.array([int(a["value"]) for a in events])
    if len(ts)!=40 or set(ys)!={1,2} or any(float(a["duration"])!=4 or abs(float(a["onset"])*1000-int(a["sample"]))>1e-5 for a in events):raise ValueError("Cue events")
    raw=mne.io.read_raw_bdf(paths["_eeg.bdf"],verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"])
        if fs!=1000 or raw.info["meas_date"] is None:raise ValueError("Clock")
        ann=raw.annotations;q=np.isin(ann.description,["left_hand","right_hand"])
        if not np.array_equal(np.rint(ann.onset[q]*fs).astype(int),ts) or not np.array_equal(np.where(ann.description[q]=="left_hand",1,2),ys):raise ValueError("BDF clock mismatch")
        x=raw.get_data(picks=list(names))*1e6;e=raw.get_data(picks=["HEO"])*1e6;date=raw.info["meas_date"].date().toordinal()
    finally:raw.close()
    # Full native windows, cue-off is not proven idle. Pre-first-cue proxy only.
    s=np.arange(fs,max(fs,ts[0]-3*fs),fs)
    out=[rows(x,e,fs,s,np.zeros(len(s),int),np.repeat("precue",len(s)),np.arange(len(s))-10000,np.full(len(s),-99),0)]
    for j,(a,c) in enumerate(zip(ts,ys,strict=True)):
        end=ts[j+1]-2*fs if j+1<len(ts) else x.shape[1]
        phases=np.array([k for k in range(-2,6) if a+k*fs>=0 and a+(k+1)*fs<=min(end,x.shape[1])]);s=a+phases*fs
        y=np.where(phases<0,0,np.where(phases<4,c,-1));kind=np.where(phases<0,"cue_off",np.where(phases<4,"hand","post"))
        out.append(rows(x,e,fs,s,y,kind,np.full(len(s),j),phases,1))
    return merge(out),names,fs,[m[stem+k]["checksum"] for k in paths],date

def train_calibration(r,names,fs,proxy=False):
    if proxy:
        pre=r["kind"]=="precue";q=pre&oc.valid(r["x"],r["e"])
        z=np.flatnonzero(q)
        if len(z)<20:return so.SpatialOcular(names,fs) # fail closed; no usable calibration
        # Split temporally before quantile reference to avoid shared samples.
        a,b=np.array_split(z,2);ea=po.rms_log(r["e"][a],fs);eb=po.rms_log(r["e"][b],fs)
        fit=a[ea>=np.median(ea)];val=b[eb>=np.median(eb)];rest=np.r_[a[ea<np.median(ea)],b[eb<np.median(eb)]]
    else:
        a=np.flatnonzero(r["kind"]=="ocular");fit=a[:int(.4*len(a))];val=a[int(.4*len(a)):int(.7*len(a))];rest=np.concatenate([z[:int(.7*len(z))] for z in [np.flatnonzero(r["kind"]==k) for k in ("eo","ec")]])
    model=so.SpatialOcular(names,fs).fit(r["x"][fit],r["e"][fit],r["x"][val],r["e"][val],r["e"][rest])
    return model

def process(r,model):
    out={k:[] for k in (*so.ARMS,"valid","stats","coupling_ant","coupling_motor","lap")}
    energy=[];ant=model.prior==1;motor=model.prior<=.4
    for i in range(0,len(r["y"]),64):
        x=r["x"][i:i+64];e=r["e"][i:i+64];a,q,s=model.apply(x,e)
        out["valid"].append(q);out["stats"].append(s)
        out["lap"].append({k:so.local_log_power(v,model.names,model.fs) for k,v in a.items()})
        for k,v in a.items():out[k].append(so.eeg_features(v,model.names,model.fs))
        for name,mask in (("coupling_ant",ant),("coupling_motor",motor)):
            vals={}
            for k,v in a.items():
                z=np.full(len(x),np.nan)
                if q.any() and mask.any():z[q]=so.coupling(v[q],e[q],model.fs,mask)
                vals[k]=z
            out[name].append(vals)
    z={k:np.concatenate(out[k]) for k in (*so.ARMS,"valid")}
    for k in ("stats","lap","coupling_ant","coupling_motor"):z[k]={j:np.concatenate([a[j] for a in out[k]]) for j in out[k][0]}
    return dict({k:v for k,v in r.items() if k not in ("x","e")},**z)

def heads(train):
    models={}
    q=(train["y"]>=0)&np.logical_and.reduce([np.isfinite(train[k]).all(1) for k in so.ARMS])
    y=np.where(train["y"][q]>2,0,train["y"][q])
    if set(y)!={0,1,2}:raise ValueError("Insufficient motor classes")
    for k in so.ARMS:
        scaler=StandardScaler().fit(train[k][q]);clf=LogisticRegression(C=.1,class_weight="balanced",max_iter=500,random_state=0).fit(scaler.transform(train[k][q]),y)
        models[k]=(scaler,clf)
    return models

def scores(r,models):
    q=np.logical_and.reduce([np.isfinite(r[k]).all(1) for k in so.ARMS]);out={}
    for k,(s,m) in models.items():
        z=np.full((len(q),3),np.nan);z[q]=m.predict_proba(s.transform(r[k][q]));out[k]=z
    return out,q
def witness(r,arm):
    """Trial-matched local laplacian band trajectories (phase0..5 vs baseline)."""
    v=r["lap"][arm] if isinstance(arm,str) else arm
    out=[]
    for tr in np.unique(r["trial"][(r["phase"]>=0)&np.isin(r["y"],[1,2])]):
        ix=np.flatnonzero(r["trial"]==tr);c=np.unique(r["y"][ix][np.isin(r["y"][ix],[1,2])])
        if len(c)!=1:continue
        pre=ix[np.isin(r["phase"][ix],[-2,-1])]
        if len(pre)!=2 or not np.isfinite(v[pre]).all():continue
        baseline=v[pre].mean(0);z=np.full((6,2,2),np.nan);load=np.full(6,np.nan)
        for j in ix:
            ph=r["phase"][j]
            if 0<=ph<6 and np.isfinite(v[j]).all():z[ph]=v[j]-baseline;load[ph]=r["stats"]["load"][j]
        if np.isfinite(z[:4]).all():out.append((int(c[0]),z,load))
    return out
def template(r):
    a=witness(r,"raw");out={}
    for c in (1,2):
        z=[v for y,v,l in a if y==c and np.isfinite(l[:4]).all() and np.max(l[:4])<.5]
        if len(z)>=5:
            arr=np.asarray(z);n=np.isfinite(arr).sum(0);out[c]=np.divide(np.nansum(arr,0),n,out=np.full((6,2,2),np.nan),where=n>0)
    return out
def witness_metrics(r,arm,ref):
    raw=witness(r,"raw");a=witness(r,arm)
    # shared trial clock: same extraction because local power is finite for all
    if len(raw)!=len(a):raise ValueError("Witness mismatch")
    err=[];rawerr=[];dist=[];rawsign=0;preserved=0;n=0;post=0
    for (c,v,l),(cc,z,ll) in zip(raw,a,strict=True):
        if c!=cc:raise ValueError("Witness label mismatch")
        q=np.isfinite(v)&np.isfinite(z);dist.extend(np.abs(z-v)[q])
        # ERD during imagery, ERS proxy after cue offset; exclude near-zero.
        sign=q&(np.abs(v)>.15);rawsign+=int(sign.sum());preserved+=int((sign&(np.sign(v)==np.sign(z))).sum())
        n+=1;post+=int(np.isfinite(v[4:]).all())
        if c in ref:
            q=q&np.isfinite(ref[c]);err.extend(np.abs(z-ref[c])[q]);rawerr.extend(np.abs(v-ref[c])[q])
    return dict(trials=n,complete_post=post,template_error=float(np.mean(err)) if err else None,raw_template_error=float(np.mean(rawerr)) if rawerr else None,
                deviation=float(np.mean(dist)) if dist else None,raw_sign_n=rawsign,sign_preserved=preserved)
def metrics(r,s):
    q=np.isfinite(s).all(1);active=q&(s[:,1:].max(1)>=.60)&(s[:,1:].max(1)>s[:,0]);pred=np.where(active,np.argmax(np.nan_to_num(s[:,1:]),1)+1,0)
    correct=[0,0];wrong=[0,0];eligible=[0,0]
    for tr in np.unique(r["trial"][q&np.isin(r["y"],[1,2])]):
        mask=(r["trial"]==tr)&q&np.isin(r["y"],[1,2]);c=np.unique(r["y"][mask])
        if len(c)!=1 or mask.sum()!=4:continue
        k=int(c[0]);eligible[k-1]+=1
        v=s[mask].mean(0);d=np.argmax(v[1:])+1 if v[1:].max()>=.60 and v[1:].max()>v[0] else 0
        correct[k-1]+=int(d==k);wrong[k-1]+=int(d not in (0,k))
    neg={}
    for g in sorted(set(r["kind"][(r["y"]==0)|(r["y"]>2)])):
        a=q&(r["kind"]==g);neg[g]=[int((a&(pred==k)).sum()) for k in (1,2)]
    a=q&(r["y"]>=0);y=np.isin(r["y"][a],[1,2]);auc=float(roc_auc_score(y,s[a,1:].sum(1))) if len(set(y))==2 else None
    return dict(correct=correct,wrong=wrong,eligible=eligible,false_windows=neg,auc=auc,valid=int(q.sum()))
def not_worse(a,b):
    return a["eligible"]==b["eligible"] and all(x>=y for x,y in zip(b["correct"],a["correct"])) and sum(b["correct"])>sum(a["correct"]) and all(x<=y for x,y in zip(b["wrong"],a["wrong"])) and a["false_windows"].keys()==b["false_windows"].keys() and all(x<=y for k in a["false_windows"] for x,y in zip(b["false_windows"][k],a["false_windows"][k]))
def route(r,s,pair):
    hi=np.isfinite(r["stats"]["load"])&(r["stats"]["load"]>=.5)
    # Invalid EOG always raw, even if a historical expert would have been selected.
    lo=r["valid"]&~hi;hi&=r["valid"];z=s["raw"].copy();v=r["lap"]["raw"].copy()
    for m,k in ((lo,pair[0]),(hi,pair[1])):
        z[m]=s[k][m];v[m]=r["lap"][k][m]
    return z,v
def choose(r,s,ref,opts):
    base=metrics(r,s["raw"]);results=[]
    for pair in opts:
        z,v=route(r,s,pair);m=metrics(r,z);w=witness_metrics(r,v,ref)
        good=not_worse(base,m) and w["template_error"] is not None and w["template_error"]<=w["raw_template_error"]+.05
        results.append(dict(pair=pair,metrics=m,witness=w,pass_risk=bool(good)))
    good=[a for a in results if a["pass_risk"]]
    return tuple(max(good,key=lambda a:sum(a["metrics"]["correct"]))["pair"]) if good else ("raw","raw"),results
def audit(r,s,pair,ref):
    z,v=route(r,s,pair);out={k:metrics(r,a) for k,a in s.items()};out["selected"]=metrics(r,z)
    w={k:witness_metrics(r,k,ref) for k in so.ARMS};w["selected"]=witness_metrics(r,v,ref)
    q=r["valid"];stats=r["stats"];valid=int(q.sum());maxs={k:float(np.nanmax(stats[k])) if q.any() else None for k in ("mu","beta","lap_mu","lap_beta","energy")}
    failures=int(((stats["mu"]>.100000001)|(stats["beta"]>.075000001)|(stats["lap_mu"]>.100000001)|(stats["lap_beta"]>.075000001)|(stats["energy"]>.250000001))[q].sum())
    high=q&(stats["load"]>=.5);low=q&(stats["load"]<.5)
    diag={}
    for n,mask in (("ocular",q&(r["kind"]=="ocular")),("high_hand",high&(r["kind"]=="hand")),("low_hand",low&(r["kind"]=="hand"))):
        diag[n]=dict(windows=int(mask.sum()),**{k:{j:float(np.nanmedian(a[mask])) if np.isfinite(a[mask]).any() else None for j,a in r[k].items()} for k in ("coupling_ant","coupling_motor")},gain={k:float(np.nanmedian(stats[k][mask])) if np.isfinite(stats[k][mask]).any() else None for k in ("anterior_gain","central_gain")})
        # Matched high/low EOG hand windows, not exact eye-motion labels.
        if n.endswith("hand"):diag[n]["correct"]={k:int((mask&np.isfinite(a).all(1)&(np.argmax(np.nan_to_num(a[:,1:]),1)+1==r["y"])).sum()) for k,a in s.items()}
    return dict(metrics=out,witness=w,valid=valid,windows=len(q),bound_fail=failures,maxima=maxs,strata=diag,routed=list(pair))
def split_proc(r,q):
    return {k:({j:a[q] for j,a in v.items()} if isinstance(v,dict) else v[q]) for k,v in r.items()}
def run(out,cohort="all",people=None,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    from itertools import product
    for ds,ids in (("a2",A2),("eye",EYE)):
        if cohort not in ("all",ds):continue
        for p in ids:
            if people and p not in people:continue
            if ds=="a2":
                raw,names,fs,sha=a2_record(p,1,prepare);cal=train_calibration(raw,names,fs)
                r=process(raw,cal);del raw
                fitmask=(r["run"]>=3)&(r["run"]<=5);selmask=r["run"]==6;holdmask=r["run"]>=7
                for k in ("eo","ec","ocular"):
                    ii=np.flatnonzero(r["kind"]==k);a=int(.7*len(ii));b=int(.85*len(ii));fitmask[ii[:a]]=True;selmask[ii[a:b]]=True;holdmask[ii[b:]]=True
                fit=split_proc(r,fitmask);sel=split_proc(r,selmask);hold=split_proc(r,holdmask)
                history_sources=[sha];date=1
            else:
                raw,names,fs,sha,date=eye_record(p,0,prepare);cal=train_calibration(raw,names,fs,True);r=process(raw,cal);del raw
                fit=split_proc(r,(r["trial"]<20));sel=split_proc(r,r["trial"]>=20)
                hh,nn,ff,hsha,hd=eye_record(p,1,prepare)
                if nn!=names or fs!=ff or hd<=date:raise ValueError("Historical date/montage")
                hold=process(hh,cal);del hh;history_sources=[sha,hsha];date=hd
            model=heads(fit);ref=template(fit)
            sc,_=scores(sel,model);pair,sres=choose(sel,sc,ref,product(so.ARMS,repeat=2))
            hs,_=scores(hold,model);accepted,hres=choose(hold,hs,ref,(pair,))
            hist=dict(source=history_sources,fit_count=cal.fit_n,validation_count=cal.validation_n,reliability=cal.reliability.tolist(),weights=cal.prior.tolist(),names=list(names),template_classes=list(ref),choice=pair,accepted=accepted,selection=sres,confirmation=hres)
            lock(out/f"{ds}-{p}-history.json",hist)
            if ds=="a2":raw,n2,f2,sha=a2_record(p,2,prepare)
            else:
                raw,n2,f2,sha,dd=eye_record(p,2,prepare)
                if dd<=date:raise ValueError("Final date order")
            if n2!=names or f2!=fs:raise ValueError("Final montage")
            held=process(raw,cal);del raw
            sc,_=scores(held,model);res=audit(held,sc,accepted,ref);res["source"]=sha
            lock(out/f"{ds}-{p}-held.json",res)
            print("HELD",ds,p,"route",accepted,"auc",res["metrics"]["selected"]["auc"],"valid",res["valid"],"fail",res["bound_fail"],flush=True)
            # Feature checkpoint deliberately contains no raw EEG/EOG.
            cache=ROOT/"features";cache.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(cache/f"{ds}-{p}-held.npz",**{k:v for k,v in held.items() if not isinstance(v,dict)},**{f"{k}_{j}":v for k,d in held.items() if isinstance(d,dict) for j,v in d.items()})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.8.0"));p.add_argument("--cohort",choices=("all","a2","eye"),default="all");p.add_argument("--people",type=int,nargs="+");p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.cohort,a.people,a.prepare)
