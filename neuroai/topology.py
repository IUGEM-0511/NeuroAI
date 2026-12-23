"""Somatotopic and covariance learning; offline only.

No labels, phase IDs or future windows enter prediction or target alignment.
Source/target alignment uses only a completed unlabeled prefix recording.
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import topology_data as d, delayed_intent_data as old_data

METHODS=("power","topology","csp","covariance","fusion","aligned_fusion")
N=d.N
# FC, C, CP rows; left, medial, right anatomical regions.
LEFT=(0,1,5,6,10,11);MID=(2,7,12);RIGHT=(3,4,8,9,13,14)
LCORE=(0,5,10);RCORE=(4,9,14)
PAIRS=((0,4),(1,3),(5,9),(6,8),(10,14),(11,13))
MIN_PREFIX=40
ALIGN=.5

def matrix_function(x,fn):
    v,u=np.linalg.eigh(np.asarray(x,dtype=float))
    w=fn(np.maximum(v,1e-8))
    return (u*w[...,None,:])@np.swapaxes(u,-1,-2)

def sym(x):
    return (x+np.swapaxes(x,-1,-2))*.5

def reference(rows):
    """Unlabeled blend of complete valid windows from available recordings."""
    v=[d.unpack(r["cov"][r["ok"]]).astype(float).mean(0) for r in rows if r["ok"].sum()>=MIN_PREFIX and r["ok"].mean()>=.8]
    if not v:return None
    c=np.mean(v,axis=0)
    return sym(c)

def whiten(c,r):
    w=matrix_function(r,lambda x:1/np.sqrt(x))
    return sym(w@c@w)

def drift(ref,target):
    if ref is None or target is None:return None
    a=whiten(target,ref)
    x=np.log(np.maximum(np.linalg.eigvalsh(a),1e-8))
    return float(np.sqrt(np.mean(x*x)))

def mixed_reference(source,prefix,alpha=ALIGN):
    if source is None or prefix is None:return None
    if not 0<=alpha<=1:raise ValueError("Alignment blend")
    return sym((1-alpha)*source+alpha*prefix)

def power(c,ref):
    return np.log(np.maximum(np.diagonal(c,axis1=-2,axis2=-1),1e-8))-np.log(np.maximum(np.diagonal(ref,axis1=-2,axis2=-1),1e-8))

def topology(p):
    """Explicit regional contrasts, bilateral lateralization and local core
    vs neighboring channels; absolute position retained, no covariance rotation.
    """
    l=p[...,LEFT].mean(-1);m=p[...,MID].mean(-1);r=p[...,RIGHT].mean(-1)
    lc=p[...,LCORE].mean(-1);rc=p[...,RCORE].mean(-1)
    v=[l,r,m,l-r,m-(l+r)/2,lc-l,rc-r,lc-rc,p[...,7]-(p[...,5]+p[...,9])/2]
    v.extend(p[...,a]-p[...,b] for a,b in PAIRS)
    return np.stack(v,axis=-1).reshape(len(p),-1)

def tangent(c):
    # Log at identity after congruence reference normalization.
    q=matrix_function(c,np.log)
    t=q[...,d.TRI[0],d.TRI[1]].copy()
    t[...,d.TRI[0]!=d.TRI[1]]*=np.sqrt(2.)
    return t.reshape(len(c),-1)

def normalized_trace(c):
    return c/np.maximum(np.trace(c,axis1=-2,axis2=-1)[...,None,None],1e-8)

class CSP:
    """Pairwise and one-v-rest regularized multi-band CSP on trial means."""
    def __init__(self,nb=2):self.nb=nb
    def fit(self,c,y,w):
        c=normalized_trace(c);filters=[]
        for a,b in ((1,2),(2,3),(1,3),(1,None),(2,None),(3,None)):
            qa=y==a;qb=(y!=a if b is None else y==b)
            if qa.sum()<2 or qb.sum()<2:raise ValueError("Missing effector trials")
            A=np.average(c[qa],axis=0,weights=w[qa]);B=np.average(c[qb],axis=0,weights=w[qb])
            for i in range(c.shape[1]):
                aa=.9*A[i]+.1*np.eye(N)/N;bb=.9*B[i]+.1*np.eye(N)/N
                e,v=eigh(aa,aa+bb)
                filters.append((i,v[:,np.r_[0:self.nb,N-self.nb:N]].copy()))
        self.filters_=tuple(filters)
        return self
    def transform(self,c):
        c=normalized_trace(c)
        return np.concatenate([np.log(np.maximum(np.einsum("ji,njk,ki->ni",w,c[:,b],w,optimize=True),1e-8)) for b,w in self.filters_],axis=1)

def sample(rows,refs,cap=60):
    """One feature per trial, balanced cap per person/class/date.
    Idle and blank map to the nonmotor class; early stimulus period omitted.
    """
    xs=[];ys=[];ps=[];ds=[];rs=[]
    for p in sorted({r["person"] for r in rows}):
        ref=refs.get(p)
        if ref is None:continue
        for date in sorted({r["date"] for r in rows if r["person"]==p}):
            z={}
            for r in rows:
                if (r["person"],r["date"])!=(p,date):continue
                q=r["ok"]&(r["phase"]!=old_data.EARLY)
                for t in np.unique(r["trial"][q]):
                    ix=q&(r["trial"]==t);label=int(r["y"][ix][0]);label=label if label in (1,2,3) else 0
                    z.setdefault(label,[]).append(d.unpack(r["cov"][ix]).mean(0))
            for y,v in sorted(z.items()):
                take=np.linspace(0,len(v)-1,min(cap,len(v))).astype(int)
                xs.extend(v[i] for i in take);ys.extend([y]*len(take));ps.extend([p]*len(take));ds.extend([date]*len(take));rs.extend([ref]*len(take))
    if not xs:raise ValueError("No trial training data")
    x=np.asarray(xs);refs=np.asarray(rs);p=power(x,refs);c=whiten(x,refs)
    return p,c,np.asarray(ys),np.asarray(ps),np.asarray(ds)

def balanced_weights(y,person):
    w=np.ones(len(y))
    for p in np.unique(person):
        for c in np.unique(y[person==p]):
            q=(person==p)&(y==c);w[q]=1/q.sum()
    return w/w.mean()

def reliability(x,y,people,days):
    """Feature stability from paired development people's date/class centroids.
    High between-class spread relative to within-class day drift gets weight.
    Only paired donor dates; local single-day models use unit weights.
    """
    signal=[];shift=[]
    for p in np.unique(people):
        dates=sorted(set(days[people==p]))
        if len(dates)<2:continue
        z=[]
        for day in (dates[0],dates[-1]):
            k=[]
            for c in range(4):
                q=(people==p)&(days==day)&(y==c)
                if not q.any():break
                k.append(x[q].mean(0))
            if len(k)==4:z.append(np.stack(k))
        if len(z)!=2:continue
        a,b=z
        signal.append(np.std((a+b)/2,axis=0))
        shift.append(np.mean(np.abs(a-b),axis=0))
    if not signal:return np.ones(x.shape[1])
    s=np.mean(signal,0);t=np.mean(shift,0)
    return np.clip(.25+.75*s/(s+t+1e-8),.25,1.)

class Binary:
    def fit(self,x,y,person,rel):
        self.scale=StandardScaler().fit(x)
        self.rel=np.asarray(rel)
        w=balanced_weights(np.asarray(y,int),person)
        self.lr=LogisticRegression(C=.2,max_iter=1000,solver="liblinear",random_state=48).fit(self.scale.transform(x)*self.rel,y,sample_weight=w)
        return self
    def score(self,x):return self.lr.predict_proba(self.scale.transform(x)*self.rel)[:,1]

class IndependentHeads:
    def __init__(self,x,y,person,rel):
        if set(y)!={0,1,2,3}:raise ValueError("Missing training class")
        self.h={}
        for name,classes,target in (("motion",(0,1,2,3),(1,2)),("direction",(1,2),(2,)),
            ("left",(0,1,2,3),(1,)),("right",(0,1,2,3),(2,)),("foot",(0,1,2,3),(3,)),("right_vs_foot",(2,3),(2,))):
            q=np.isin(y,classes);self.h[name]=Binary().fit(x[q],np.isin(y[q],target),person[q],rel)
    def score(self,x):return {k:b.score(x) for k,b in self.h.items()}

class Models:
    def __init__(self,rows,refs):
        p,c,y,g,j=sample(rows,refs);w=balanced_weights(y,g)
        self.csp=CSP().fit(c,y,w)
        self.heads={};self.reliability={}
        feat=self.features(p,c)
        for name,x in feat.items():
            rel=reliability(x,y,g,j)
            # Power matched baseline has no stability weighting; fusion does.
            if name!="fusion":rel=np.ones_like(rel)
            self.reliability[name]=rel
            self.heads[name]=IndependentHeads(x,y,g,rel)
    def features(self,p,c):
        a=p.reshape(len(p),-1);b=topology(p);f=self.csp.transform(c);t=tangent(c)
        return dict(power=a,topology=b,csp=f,covariance=t,fusion=np.concatenate((a,b,f,t),axis=1))
    def predict(self,c,ref):
        p=power(c,ref);z=self.features(p,whiten(c,ref))
        return {k:self.heads[k].score(v) for k,v in z.items()}
    def predict_fusion(self,c,ref):
        p=power(c,ref);z=self.features(p,whiten(c,ref))["fusion"]
        return self.heads["fusion"].score(z)

def mix(a,b):
    if b is None:return a
    return {k:.5*a[k]+.5*b[k] for k in a}

def person_setup(rows,shared):
    refs={};local={};hold=[];train=[]
    for p in sorted({r["person"] for r in rows}):
        a=sorted([r for r in rows if r["person"]==p],key=lambda r:r["run"])
        if len(a)<2:continue
        t=a[:-1];v=a[-1:]
        ref=reference(t)
        if ref is None:continue
        try:local[p]=Models(t,{p:ref})
        except ValueError:continue
        refs[p]=ref;hold+=v;train+=t
    return dict(refs=refs,local=local,hold=hold,train=train)

def score(rows,shared,setup,adapt=False):
    """Return per-method predictions, same scored rows; first run of a date
    is an unlabeled reference only. For held first-date runs adapt=False.
    """
    result={k:[] for k in METHODS};diag=[]
    groups=sorted({(r["person"],r["date"]) for r in rows})
    for p,day in groups:
        rr=sorted([r for r in rows if (r["person"],r["date"])==(p,day)],key=lambda r:r["run"])
        ref=setup["refs"].get(p);local=setup["local"].get(p)
        prefix=reference(rr[:1]) if adapt and rr[0]["run"]==0 else None
        ar=mixed_reference(ref,prefix) if adapt else ref
        diag.append(dict(person=p,date=day,prefix_run=rr[0]["run"] if adapt else None,
            drift=drift(ref,prefix),aligned=ar is not None,personal=local is not None))
        for row in (rr[1:] if adapt and rr[0]["run"]==0 else rr):
            q=row["ok"]&(row["phase"]!=old_data.EARLY)
            # quality and frozen reference, not labels, govern score eligibility
            n=len(q);score={k:{name:np.full(n,np.nan) for name in ("motion","direction","left","right","foot","right_vs_foot")} for k in METHODS}
            if q.any() and ref is not None:
                c=d.unpack(row["cov"][q]).astype(float)
                s=shared.predict(c,ref);t=local.predict(c,ref) if local is not None else {}
                for method in METHODS[:-1]:
                    v=mix(s[method],t.get(method))
                    for name,a in v.items():score[method][name][q]=a
                if ar is not None:
                    v=mix(shared.predict_fusion(c,ar),local.predict_fusion(c,ar) if local is not None else None)
                    for name,a in v.items():score["aligned_fusion"][name][q]=a
            for k in METHODS:
                r={a:row[a] for a in ("person","domain","date","run","ok","y","phase","trial","tick")}
                r.update(score[k]);result[k].append(r)
    return result,diag
