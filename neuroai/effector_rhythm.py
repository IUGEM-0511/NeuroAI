"""Lightweight effector-specific EEG frequency selection, research only."""
import numpy as np
from . import topology as t, topology_data as td, effector_rhythm_data as d, delayed_intent_data as old

HEADS=(("motion",(0,1,2,3),(1,2)),("direction",(1,2),(2,)),("left",(0,1,2,3),(1,)),
       ("right",(0,1,2,3),(2,)),("foot",(0,1,2,3),(3,)),("right_vs_foot",(2,3),(2,)),("left_vs_foot",(1,3),(1,)))
MU=((8,12),(6,10),(8,10),(10,12),(10,14),(8,14),(12,14))
BETA=((16,22),(12,16),(14,18),(16,20),(18,24),(20,26),(22,30),(26,30))
METHODS=("power","topology","adaptive_single","topology_multi","adaptive_multi","aligned_multi")
DEFAULT=(MU[0],BETA[0])

def band_power(x,bands):
    a=[]
    for lo,hi in bands:
        q=[i for i,(l,h) in enumerate(d.BANDS) if l>=lo and h<=hi]
        if not q or d.BANDS[q[0]][0]!=lo or d.BANDS[q[-1]][1]!=hi:raise ValueError("Band outside grid")
        a.append(x[...,q,:].mean(axis=-2))
    return np.stack(a,axis=-2)

def band_log(x,ref,bands):
    return np.log(np.maximum(band_power(x,bands),1e-8))-np.log(np.maximum(band_power(ref,bands),1e-8))

def ref(rows):
    z=[r["power"][r["ok"]].astype(float).mean(0) for r in rows if r["ok"].sum()>=40 and r["ok"].mean()>=.8]
    return np.mean(z,axis=0) if z else None

def mix_ref(a,b):
    return None if a is None or b is None else .5*a+.5*b

def shift(a,b):
    return None if a is None or b is None else float(np.sqrt(np.mean(np.log(np.maximum(b,1e-8)/np.maximum(a,1e-8))**2)))

def sample(rows,refs,cap=60):
    x=[];y=[];g=[];j=[];a=[]
    for p,day in sorted({(r["person"],r["date"]) for r in rows}):
        if refs.get(p) is None:continue
        z={}
        for r in rows:
            if (r["person"],r["date"])!=(p,day):continue
            q=r["ok"]&(r["phase"]!=old.EARLY)
            for i in np.unique(r["trial"][q]):
                ix=q&(r["trial"]==i);c=int(r["y"][ix][0]);c=c if c in (1,2,3) else 0
                z.setdefault(c,[]).append(r["power"][ix].mean(0))
        for c,v in sorted(z.items()):
            take=np.linspace(0,len(v)-1,min(cap,len(v))).astype(int)
            x.extend(v[i] for i in take);y.extend([c]*len(take));g.extend([p]*len(take));j.extend([day]*len(take));a.extend([refs[p]]*len(take))
    if not x:raise ValueError("No eligible training samples")
    return np.asarray(x),np.asarray(a),np.asarray(y),np.asarray(g),np.asarray(j)

def topo(p):
    if p.shape[-1]==15:return t.topology(p)
    if p.shape[-1]!=14:raise ValueError("Unknown montage")
    # CPz is absent in WRCC. Preserve all lateral contrasts and use FCz/Cz
    # for medial activity; no interpolation or artificial channel.
    idx=lambda a:tuple(i-(i>12) for i in a if i!=12)
    l=p[...,idx(t.LEFT)].mean(-1);mid=p[...,idx(t.MID)].mean(-1);r=p[...,idx(t.RIGHT)].mean(-1)
    lc=p[...,idx(t.LCORE)].mean(-1);rc=p[...,idx(t.RCORE)].mean(-1)
    v=[l,r,mid,l-r,mid-(l+r)/2,lc-l,rc-r,lc-rc,p[...,7]-(p[...,5]+p[...,9])/2]
    v.extend(p[...,idx((a,))[0]]-p[...,idx((b,))[0]] for a,b in t.PAIRS)
    return np.stack(v,axis=-1).reshape(len(p),-1)

def band_evidence(x,a,y,g,j,classes,target,band):
    """Trial-mean standardized topographic class separation; stability across
    historical person/date strata penalizes inconsistent effect vectors."""
    v=topo(band_log(x,a,(band,)));effects=[]
    for p,day in sorted(set(zip(g,j))):
        q=(g==p)&(j==day)&np.isin(y,classes);pos=q&np.isin(y,target);neg=q&~np.isin(y,target)
        if min(pos.sum(),neg.sum())<4:continue
        b=v[pos];c=v[neg]
        denom=np.sqrt((b.var(0)+c.var(0))/2+.05)
        effects.append(np.clip((b.mean(0)-c.mean(0))/denom,-4,4))
    if not effects:return 0.
    z=np.stack(effects);signal=np.sqrt(np.mean(z.mean(0)**2));unstable=np.sqrt(np.mean(z.var(0)))
    return float(signal/(1+unstable))

def choose(x,a,y,g,j,classes,target):
    best=[]
    for grid in (MU,BETA):
        s=[band_evidence(x,a,y,g,j,classes,target,b) for b in grid]
        # Fixed tie-breaking favors broad default and shrinkage rather than narrow peaks.
        best.append(grid[int(np.argmax(np.asarray(s)-.025*np.arange(len(s))))])
    return tuple(best)

def features(x,a,mode,bands=DEFAULT):
    q=band_log(x,a,td.BANDS)
    if mode=="power":return q.reshape(len(x),-1)
    v=topo(q)
    if mode=="adaptive":v=np.concatenate((v,topo(band_log(x,a,bands))),axis=1)
    return v

class HeadModel:
    def __init__(self,rows,refs,mode):
        x,a,y,g,j=sample(rows,refs);self.mode=mode;self.bands={};self.models={}
        # All heads independently fit, with original shared topology/power control.
        for name,classes,target in HEADS:
            q=np.isin(y,classes);Y=np.isin(y[q],target)
            if len(set(Y))!=2:raise ValueError("Missing head class "+name)
            b=choose(x,a,y,g,j,classes,target) if mode=="adaptive" else DEFAULT
            self.bands[name]=b
            z=features(x[q],a[q],mode,b)
            self.models[name]=t.Binary().fit(z,Y,g[q],np.ones(z.shape[1]))
    def score(self,x,a):
        return {k:h.score(features(x,a,self.mode,self.bands[k])) for k,h in self.models.items()}

def subset(r,q,run=None):
    v={k:(a[q].copy() if isinstance(a,np.ndarray) else a) for k,a in r.items()}
    if run is not None:v["run"]=run
    return v

def split(rows,dom):
    """Input calibration records only. Separate model fitting and risk hold.
    Zhou day 1 (or 2), day 4 first run for repeat model, day 4 second and day 5
    all available for risk calibration. Wang first 160 vs last 80 trials.
    WRCC numbered trial files 0–44 train, 45–59 risk hold.
    """
    if dom=="zhou":
        first=min(r["date"] for r in rows)
        z=sorted([r for r in rows if r["date"]==first],key=lambda r:r["run"])
        a=z[:-1];h=z[-1:]
        second=sorted([r for r in rows if r["date"]==3],key=lambda r:r["run"])
        multi=a+[r for r in second if r["run"]==0]
        hold=[r for r in second if r["run"]==1]+[r for r in rows if r["date"]==4]
        return a,h,multi,hold
    if dom=="wang":
        r=rows[0];q=r["trial"]<160;return [subset(r,q,0)],[subset(r,~q,1)],[],[]
    if dom=="wrcc":
        r=rows[0];a=r["trial"]<45;h=(r["trial"]>=45)&(r["trial"]<60)
        return [subset(r,a,0)],[subset(r,h,1)],[],[]
    raise ValueError(dom)

def setups(rows,shared):
    out={}
    for person in sorted({r["person"] for r in rows}):
        rr=[r for r in rows if r["person"]==person];dom=rr[0]["domain"]
        a,h,m,b=split(rr,dom);ra=ref(a);rm=ref(m) if m else None
        z=dict(person=person,domain=dom,single_ref=ra,multi_ref=rm,first_hold=h,multi_hold=b,models={},train_dates=sorted({r["date"] for r in m}))
        for name,train,r,mode in (("power",a,ra,"power"),("topology",a,ra,"topology"),("adaptive_single",a,ra,"adaptive"),
            ("topology_multi",m,rm,"topology"),("adaptive_multi",m,rm,"adaptive")):
            if r is None:continue
            try:z["models"][name]=HeadModel(train,{person:r},mode)
            except ValueError:continue
        out[person]=z
    return out

def combine(s,l):
    return {k:.5*s[k]+.5*l[k] for k in s}
def score(rows,shared,setup,prefix=None):
    """All requested rows scored; prefix is an earlier completed unlabeled block only.
    Unavailable multi-date models abstain, not silently substitute a single-date model."""
    result={k:[] for k in METHODS};diagn=[]
    for p,day in sorted({(r["person"],r["date"]) for r in rows}):
        z=setup.get(p,{});sr=z.get("single_ref");mr=z.get("multi_ref")
        pre=ref([r for r in (prefix or []) if (r["person"],r["date"])==(p,day)])
        ar=mix_ref(mr,pre)
        diagn.append(dict(person=p,date=day,single_background_shift=shift(sr,pre),multi_background_shift=shift(mr,pre),
                           multi_ref=mr is not None,prefix=pre is not None))
        for r in sorted([r for r in rows if (r["person"],r["date"])==(p,day)],key=lambda r:r["run"]):
            q=r["ok"]&(r["phase"]!=old.EARLY);n=len(q)
            for method in METHODS:
                model_name="adaptive_multi" if method=="aligned_multi" else method
                rr=ar if method=="aligned_multi" else (mr if method.endswith("_multi") else sr)
                local=z.get("models",{}).get(model_name)
                v={k:np.full(n,np.nan) for k,_,_ in HEADS}
                if q.any() and rr is not None and local is not None:
                    mode=local.mode;u=combine(shared[mode].score(r["power"][q],rr),local.score(r["power"][q],rr))
                    for k,a in u.items():v[k][q]=a
                a={k:r[k] for k in ("person","domain","date","run","ok","y","phase","trial","tick")};a.update(v);result[method].append(a)
    return result,diagn
