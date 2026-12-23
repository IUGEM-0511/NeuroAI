"""Research-only motor-specific rhythm evidence. No test annotations in inference.

Absolute dB relative to a person's explicitly collected nonmotor baseline; causal
past-reference changes; central-vs-control regional contrasts; independent
lateralization check. ERD/ERS are evidence, not a proof of intent.
"""
from dataclasses import dataclass
import numpy as np
from . import personal_cognition as pc
from . import personal_cognition_data as old
from . import physio_evidence_data as fresh

DB=10/np.log(10)
STATE={"shin_a":(0,4),"cmx":(0,4,7),"net":(0,),"longrest":(0,)}
REGIONS={
 "shin_a":(("FCC3h","FCC5h","CCP3h","CCP5h"),("FCC4h","FCC6h","CCP4h","CCP6h"),("F3","F4","AFF1h","AFF2h"),("P3","P4","POO1","POO2","Pz")),
 "cmx":(("FC3","C1","C3","CP1"),("FC4","C2","C4","CP2"),("F3","F4","Fz"),("P3","P4","PO3","PO4","Pz")),
 "net":(("FC3","C3","CP3"),("FC4","C4","CP4"),("F3","F4","Fz"),("P3","P4","Pz","O1","O2"))}
REGIONS["longrest"]=REGIONS["net"]

def channels(domain):
    return old.SHIN if domain=="shin_a" else old.CMX if domain=="cmx" else fresh.CHANNELS

def region_power(x,domain):
    n=len(channels(domain));x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]<4*n:raise ValueError("Feature shape")
    p=x[:,:4*n].reshape(len(x),4,n)*DB
    # Mu 8–13, low beta 13–20, high beta 20–30; 4–8 Hz theta control.
    out=np.stack([p[:,:,[channels(domain).index(c) for c in names]].mean(2) for names in REGIONS[domain]],axis=2)
    pairs=old.PAIRS[domain] if domain in ("shin_a","cmx") else fresh.PAIRS
    width=4*(2*n+2*len(pairs))
    if x.shape[1]==width+8:out[:,:,:2]=x[:,-8:].reshape(len(x),4,2)*DB
    elif x.shape[1]!=width:raise ValueError("Unexpected feature width")
    return out

def causal_reference(power,ok,end):
    """Median of earlier complete windows ending 4–12 s before current end.
    No future, no task labels, no cross-file state. Missing support -> NaN.
    """
    power=np.asarray(power,float);ok=np.asarray(ok,bool);end=np.asarray(end,float)
    if len(power)!=len(ok) or len(end)!=len(ok) or np.any(np.diff(end)<=0):raise ValueError("Bad timeline")
    out=np.full_like(power,np.nan)
    for i,t in enumerate(end):
        a=np.searchsorted(end,t-12.-1e-8);b=np.searchsorted(end,t-4.+1e-8,side="right")
        q=ok[a:b]&np.isfinite(power[a:b]).all((1,2))
        if q.sum()>=6:out[i]=np.median(power[a:b][q],0)
    return out

@dataclass
class RhythmProfile:
    domain:str
    states:tuple
    centers:np.ndarray
    scales:np.ndarray
    counts:tuple
    full:pc.Profile
    @classmethod
    def fit(cls,domain,records):
        x,y=pc.labeled(records);states=STATE[domain]
        full=pc.Profile.fit(x,y,states)
        power=region_power(x,domain);centers=[];scales=[];counts=[]
        for s in states:
            v=power[y==s]
            if len(v)<8:raise ValueError("Insufficient negative-state data")
            m=np.median(v,0);centers.append(m);scales.append(np.maximum(np.median(np.abs(v-m),0)*1.4826,.5));counts.append(len(v))
        return cls(domain,states,np.stack(centers),np.stack(scales),tuple(counts),full)
    def refresh(self,records):
        """Explicit earlier rest-only onboarding on target day, never scored audit."""
        x,y=pc.labeled(records);p=region_power(x[y==0],self.domain)
        if len(p)<16:return self,{"available":False,"updated":False,"rest_windows":len(p)}
        cur=np.median(p,0);drift=float(np.mean(np.abs(cur[1:]-self.centers[0,1:])))
        # Small shifts retain original reference. Large shifts blend only negatives.
        if drift<1.:return self,{"available":True,"updated":False,"rest_windows":len(p),"drift_db":drift}
        c=self.centers.copy();c[0]=.5*c[0]+.5*cur
        z=self.full.centers.copy();z[0]=.5*z[0]+.5*np.median(x[y==0],0)
        full=pc.Profile(self.full.states,z,self.full.scales.copy(),self.full.counts)
        return RhythmProfile(self.domain,self.states,c,self.scales.copy(),self.counts,full),{"available":True,"updated":True,"rest_windows":len(p),"drift_db":drift}
    def extract(self,x,ok,end):
        p=region_power(x,self.domain);ok=np.asarray(ok,bool)&np.isfinite(p).all((1,2))
        # Select context by frontal/posterior evidence only, never by central
        # activity or task label. This prevents explaining away central ERD as math.
        residual=(p[:,None]-self.centers[None])/self.scales[None]
        dist=np.sqrt(np.mean(residual[:,:,1:,2:]**2,axis=(2,3)))
        best=np.argmin(np.where(np.isfinite(dist),dist,np.inf),axis=1)
        d=p-self.centers[best]
        rest=p-self.centers[0]
        past=causal_reference(p,ok,end)
        local=np.where(np.isfinite(past),p-past,0.)
        def physical(v):
            a=v[:,1:,:];l,r,f,b=a.transpose(2,0,1);control=(f+b)/2
            # Absolute ERD/ERS central, common cognitive rhythm removal,
            # lateral contrast, and no global cognitive class logits.
            return np.concatenate([l,r,l-control,r-control,r-l],axis=1)
        f=np.clip(np.concatenate([physical(rest),physical(d),physical(local)],axis=1),-40,40)
        a=d[:,1:,:];l,r,fr,pa=a.transpose(2,0,1);ctrl=(fr+pa)/2.
        # A single frequency band must jointly support attenuation & specificity.
        erd=np.maximum(-l,-r);specific=np.maximum(ctrl-l,ctrl-r)
        evidence=np.max(np.minimum(erd-.5,specific-.25),axis=1)
        lateral=np.mean(r[:,:2]-l[:,:2],axis=1)
        # Independent hand verification; positive lateral = stronger left
        # hemisphere attenuation, consistent with right hand (not definitive).
        right=(lateral>=0)&(np.max(-l,axis=1)>=.5)
        left=(lateral<=0)&(np.max(-r,axis=1)>=.5)
        direction=np.clip(np.concatenate([rest[:,1:,1]-rest[:,1:,0],d[:,1:,1]-d[:,1:,0],local[:,1:,1]-local[:,1:,0]],axis=1),-40,40)
        control=np.clip(np.concatenate([rest[:,:,2:].reshape(len(x),-1),d[:,:,2:].reshape(len(x),-1),local[:,:,2:].reshape(len(x),-1)],axis=1),-40,40)
        return dict(feat=f,direction=direction,control=control,ok=ok,evidence=evidence,right=right,left=left,rest_db=rest,context_db=d)

def extract(profile,r):
    return profile.extract(r["x"],r["ok"],r["end"])

def safe_profile(domain,records):
    try:return RhythmProfile.fit(domain,records)
    except ValueError:return None

def _collect(profile,records,kind):
    xx=[];dd=[];yy=[]
    for r in records:
        a=extract(profile,r);q=a["ok"]&np.isin(r["y"],list(pc.NEGATIVE|pc.POSITIVE))
        if q.any():xx.append(a[kind][q]);dd.append(a["direction"][q]);yy.append(r["y"][q])
    if not xx:raise ValueError("No usable record")
    return np.concatenate(xx),np.concatenate(dd),np.concatenate(yy)

def train(people,ids,kind,has_direction,refresh=False):
    xx=[];dd=[];yy=[];gg=[]
    for p in ids:
        prof,cal,ref,audit=people[p]
        if prof is None:continue
        if refresh and ref:prof,_=prof.refresh(ref)
        try:x,d,y=_collect(prof,audit,kind)
        except ValueError:continue
        xx.append(x);dd.append(d);yy.append(y);gg.extend([p]*len(y))
    if len(xx)<2:raise ValueError("Insufficient profiles")
    y=np.concatenate(yy);g=np.asarray(gg)
    return pc.Head(np.concatenate(xx),y,g),pc.Head(np.concatenate(dd),y,g,True) if has_direction else None

def predict(people,ids,kind,heads,verified=False,refresh=False,local=True):
    m,d=heads;out=[];drift={}
    for p in ids:
        prof,cal,reference,audit=people[p];lm=ld=None
        if prof is not None:
            if local:
                try:
                    x,z,y=_collect(prof,cal,kind);g=np.full(len(y),p)
                    lm=pc.Head(x,y,g)
                    if d is not None:ld=pc.Head(z,y,g,True)
                except ValueError:pass
            if reference:
                try:
                    updated,diag=prof.refresh(reference);drift[p]=diag
                    if refresh:prof=updated
                except ValueError:drift[p]={"available":False,"updated":False}
        for r in audit:
            n=len(r["end"]);ok=np.zeros(n,bool);motion=np.full(n,np.nan);hand=np.full(n,np.nan) if d is not None else None
            if prof is not None:
                a=extract(prof,r);ok=a["ok"].copy()
                if verified:ok&=np.isfinite(a["evidence"])&(a["evidence"]>=0)
                if ok.any():
                    motion[ok]=m.score(a[kind][ok])
                    if lm is not None:motion[ok]=.6*motion[ok]+.4*lm.score(a[kind][ok])
                    if d is not None:
                        hand[ok]=d.score(a["direction"][ok])
                        if ld is not None:hand[ok]=.6*hand[ok]+.4*ld.score(a["direction"][ok])
                        if verified:
                            wrong=((hand>=.5)&~a["right"])|((hand<.5)&~a["left"]);hand[wrong]=np.nan
            out.append(dict(person=p,session=r["session"],task=r["task"],domain=r["domain"],end=r["end"],y=r["y"],trial=r["trial"],on=r["on"],ok=ok,motion=motion,direction=hand,profile_ready=prof is not None))
    return out,drift

def baseline_train(people,ids,has_direction):
    xx=[];dd=[];yy=[];gg=[]
    for p in ids:
        prof,cal,ref,audit=people[p]
        if prof is None:continue
        try:x,y=pc.labeled(audit)
        except ValueError:continue
        xx.append(prof.full.transform(x,"personal"));yy.append(y);gg.extend([p]*len(y))
        if has_direction:dd.append(pc.direction_features(x,prof.full,prof.domain,"personal"))
    y=np.concatenate(yy);g=np.asarray(gg)
    return pc.Head(np.concatenate(xx),y,g),pc.Head(np.concatenate(dd),y,g,True) if has_direction else None

def baseline_predict(people,ids,heads,local=True):
    m,d=heads;out=[]
    for p in ids:
        prof,cal,ref,audit=people[p];lm=ld=None
        if prof is not None and local:
            try:
                x,y=pc.labeled(cal);g=np.full(len(y),p);lm=pc.Head(prof.full.transform(x,"personal"),y,g)
                if d is not None:ld=pc.Head(pc.direction_features(x,prof.full,prof.domain,"personal"),y,g,True)
            except ValueError:pass
        for r in audit:
            ok=r["ok"].copy();n=len(ok);a=np.full(n,np.nan);h=np.full(n,np.nan) if d is not None else None
            if prof is None:ok[:]=False
            if ok.any():
                x=r["x"][ok];v=prof.full.transform(x,"personal");a[ok]=m.score(v)
                if lm is not None:a[ok]=.6*a[ok]+.4*lm.score(v)
                if d is not None:
                    v=pc.direction_features(x,prof.full,prof.domain,"personal");h[ok]=d.score(v)
                    if ld is not None:h[ok]=.6*h[ok]+.4*ld.score(v)
            out.append(dict(person=p,session=r["session"],task=r["task"],domain=r["domain"],end=r["end"],y=r["y"],trial=r["trial"],on=r["on"],ok=ok,motion=a,direction=h,profile_ready=prof is not None))
    return out

def protect(base,witness,min_motion=.5):
    """Only veto a prior candidate. No score increases and no alternative hand.
    Both learned physiological evidence and the independent regional check
    (already represented by the verified witness mask) must agree.
    """
    if len(base)!=len(witness) or not 0<=min_motion<=1:raise ValueError("Witness mismatch")
    out=[]
    for a,z in zip(base,witness):
        if any(a[k]!=z[k] for k in ("person","domain","session","task")) or not np.array_equal(a["end"],z["end"]):raise ValueError("Witness timeline mismatch")
        ok=a["ok"]&z["ok"]&np.isfinite(z["motion"])&(z["motion"]>=min_motion)&(z["motion"]<=1)
        m=np.where(ok,a["motion"],np.nan)
        h=None
        if a["direction"] is not None:
            p=np.asarray(a["direction"]);v=z["direction"]
            if v is None or np.asarray(v).shape!=p.shape:raise ValueError("Missing independent direction")
            h=np.where(ok&np.isfinite(p)&np.isfinite(v)&((p>=.5)==(v>=.5)),p,np.nan)
        out.append(dict(a,ok=ok,motion=m,direction=h))
    return out
