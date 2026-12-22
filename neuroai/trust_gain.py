"""v2.5 independent correctness scores and category-preserving net gain.

Offline classification only. Independent training stage, not statistically
independent predictions. Empirical counts are NOT deployment guarantees.
"""
from itertools import product
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .protected_evidence import packed_records,_baseline_hits,_emit,_views,_mask
from .tiered_risk import CLASSES,_groups

VARIANTS=("meta_veto","meta_additive","meta_net")
REFERENCE="separated"
GRID=(.05,.10,.20,.30,.40,.50,.60,.70,.80,.90,.95,.98,.995)
VETO=(0.,.10,.20,.30,.40,.50,.60,.70,.80,.90,.95,.98)
MIN_SUPPORT=8
MAX_TIERS=3

def _features(raw,r):
    """Class-conditional features from UNCALIBRATED expert heads, without
    mixture parameters, labels or future windows. Past features reset at
    boundaries / invalid / gross / quality-stratum changes.
    """
    ok=np.asarray(r["ok"]);s=np.asarray(r["strata"]);sev=np.asarray(r["severity"])
    a,p,l=(np.asarray(raw[k],float) for k in ("a","p","l"));n=int(ok.sum())
    if ok.ndim!=1 or ok.dtype!=bool or s.shape!=(n,) or sev.shape!=(n,) or a.shape!=(n,3) or p.shape!=(n,3,4) or l.shape!=p.shape:
        raise ValueError("Invalid trust chronology.")
    if not all(np.isfinite(x).all() and (x>=0).all() and (x<=1+1e-6).all() for x in (a,p,l,sev)) or not all(np.allclose(x.sum(2),1.,atol=1e-5) for x in (p,l)) or not np.isin(s,(-1,0,1)).all():
        raise ValueError("Invalid trust scores.")
    q=(p+l)/2;idx=np.flatnonzero(ok);st=np.full(len(ok),-2,int);st[ok]=s
    xx=[];support=np.zeros((len(ok),4),int)
    for ci in range(4):
        other=[k for k in range(4) if k!=ci]
        joint=a*q[:,:,ci]
        cur=np.column_stack((a,p[:,:,ci],l[:,:,ci],p[:,:,ci]-p[:,:,other].max(2),
            l[:,:,ci]-l[:,:,other].max(2),joint,sev,(s==1).astype(float)))
        hist=np.zeros((len(ok),3));hist[ok]=joint
        past=np.zeros_like(hist);count=np.zeros(len(ok))
        contiguous=st>=0
        for lag in (1,2):
            same=np.zeros(len(ok),bool)
            same[lag:]=(st[lag:]==st[:-lag])&(st[lag:]>=0)
            contiguous&=same
            valid=contiguous.copy()
            tmp=np.zeros_like(hist);tmp[lag:]=hist[:-lag]
            past[valid]+=tmp[valid];count[valid]+=1
        prev=past[idx]/np.maximum(count[idx,None],1)
        xx.append(np.column_stack((cur,prev,joint-prev,count[idx]/2)))
        support[ok,ci]=((a>=.5)&(q.argmax(2)==ci)).sum(1)
    return np.stack(xx,axis=1),support

def fit_detector(records):
    """Records are (raw heads, chronological labeled record) from T4 and
    mixture-rest ONLY; heads already frozen on T1–3. Fit one regularized
    binary logistic model per candidate class. Scores are rankings, not
    calibrated intent probabilities (balanced class weights).
    """
    features=[];labels=[]
    for raw,r in records:
        x,_=_features(raw,r);ok=r["ok"];y=np.asarray(r["truth"])[ok]
        if r["group"]>=3:y=np.zeros(len(y),int)
        use=(y>=0)&(r["strata"]>=0)&(np.flatnonzero(ok)%3==0)
        features.append(x[use]);labels.append(y[use])
    x=np.concatenate(features);y=np.concatenate(labels)
    models=[];counts=[]
    for c in CLASSES:
        z=(y==c);counts.append(int(z.sum()))
        if min(z.sum(),(~z).sum())<MIN_SUPPORT:
            models.append(None);continue
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.25,class_weight="balanced",max_iter=400,solver="lbfgs",random_state=0))
        m.fit(x[:,c-1],z);models.append(m)
    return dict(models=models,counts=counts,n=len(y))

def trust_scores(detector,raw,r):
    x,support=_features(raw,r);ok=r["ok"];score=np.zeros((len(ok),4))
    for c,m in zip(CLASSES,detector["models"]):
        if m is not None and len(x):score[ok,c-1]=m.predict_proba(x[:,c-1])[:,1]
    score[ok]=np.where((r["strata"]>=0)[:,None],score[ok],0.)
    support[ok]=np.where((r["strata"]>=0)[:,None],support[ok],0)
    return score,support

def reference(p,base,rescue,audited):
    """Reconstruct v2.4 separated reference and its occupied/conflict mask,
    using gate primary tiers on T5, actual approved tiers on T6/E.
    """
    hits=_baseline_hits(p,base,audited);d,n=_emit(hits)
    views={cfg:(v,lag) for cfg,v,lag in _views(p,"separated")}
    rr=np.zeros_like(hits)
    for c in CLASSES:
        row=rescue[str(c)]
        if audited:
            i=row["selected"]
            if i is None:continue
            t=row["tiers"][i]
            if not t.get("audit_pass",False):continue
        else:
            if not row:continue
            t=row[0]
        view,lag=views[(t["proposal"],t["verifier"],t["history"])]
        if lag!=t["lag"]:raise ValueError("Changed verification lag.")
        rr[c-1]=_mask(p,view,c,t,lag)&(n==0)
    extra,num=_emit(rr);d[extra>0]=extra[extra>0]
    return d,(n>0)|(num>0),int((n>1).sum()+(num>1).sum())

class RiskContext:
    """Exact directional cell counts with zero cross-pair/condition/stratum
    transfers. Every additional wrong labeled trial must have already had
    that same wrong output in the reference, not merely a similar count.
    Rest budgets are per recording, per quality stratum. Class-wise tests
    compose: no new wrong trial identity globally or per true class.
    """
    def __init__(self,p,base,c):
        self.c=c;self.base=base==c;self.y=p["truth"];self.g=p["group"]
        ok=p["ok"];self.trial=p["trial"];self.st=np.full(len(ok),-2,int);self.st[ok]=p["strata"]
        self.neg=ok&(self.g<3)&(self.y>=0)&(self.y!=c)
        self.cells=[]
        for k,y,s in product(range(3),range(5),(0,1)):
            if y==c:continue
            ix=np.flatnonzero(ok&(self.g==k)&(self.y==y)&(self.st==s))
            if len(ix):self.cells.append(ix)
        for record in np.unique(p["record"][ok&(self.g>=3)]):
            for s in (0,1):
                ix=np.flatnonzero(ok&(p["record"]==record)&(self.st==s))
                if len(ix):self.cells.append(ix)
        self.caps=[int(self.base[ix].sum()) for ix in self.cells]
        # A trial can contain both idle and active labels. Protect each
        # exact true/emitted pair's trial identity, not just the union.
        self.forbidden=np.zeros(len(ok),bool)
        for y in range(5):
            cell=self.neg&(self.y==y)
            prior=np.unique(self.trial[self.base&cell])
            self.forbidden|=cell&~np.isin(self.trial,prior)
        self.correct=[np.flatnonzero(ok&(self.g==k)&(self.y==c)) for k in range(3)]
        self.base_correct=np.array([self.base[ix].sum() for ix in self.correct])
        self.known_negative=self.neg|(ok&(self.g>=3))
        self.base_error=int((self.base&self.known_negative).sum())

    def check(self,mask):
        if (mask&self.forbidden).any():return None
        if any(mask[ix].sum()>cap for ix,cap in zip(self.cells,self.caps)):return None
        gain=np.array([mask[ix].sum() for ix in self.correct])-self.base_correct
        if (gain<0).any():return None
        errors=self.base_error-int((mask&self.known_negative).sum())
        # Require a useful empirical change, not a silent gate.
        if not gain.sum() and not errors:return None
        return dict(correct_gain=gain.tolist(),error_reduction=errors,
                    removed_correct=int((self.base&~mask&(self.y==self.c)).sum()),
                    added_correct=int((~self.base&mask&(self.y==self.c)).sum()),
                    removed_negative=int((self.base&~mask&self.known_negative).sum()),
                    added_negative=int((~self.base&mask&self.known_negative).sum()))

def _trust_valid(p,score,support):
    n=len(p["ok"])
    if score.shape!=(n,4) or support.shape!=(n,4) or not np.isfinite(score).all() or ((score<0)|(score>1)).any() or not np.isin(support,(0,1,2,3)).all():
        raise ValueError("Invalid reliability scores.")

def _eligible(p,occupied,score,support,c,threshold,minimum,shift):
    s=np.full(len(p["ok"]),-2,int);s[p["ok"]]=p["strata"]
    return (~occupied)&((s==0)|((s==1)&shift))&(score.argmax(1)==c-1)&(score[:,c-1]>=threshold)&(support[:,c-1]>=minimum)

def _candidate_mask(p,base,occupied,score,support,c,t):
    keep=(base==c)&(score[:,c-1]>=t["veto"])
    add=np.zeros(len(base),bool)
    if t["rescue"] is not None:add=_eligible(p,occupied,score,support,c,t["rescue"],t["support"],t["shift_enabled"])
    return keep|add

def select_policies(p,base,occupied,score,support):
    """T5 only. Candidate alternatives are gate-ranked (maximum 3 unique
    output masks), frozen before T6. No new search after audit.
    """
    _trust_valid(p,score,support);out={};shift=_groups(p)["shift"]
    for method in VARIANTS:
        family={}
        for c in CLASSES:
            ctx=RiskContext(p,base,c);candidates=[];seen=set()
            thresholds=(0.,) if method=="meta_additive" else VETO
            rescues=(None,) if method=="meta_veto" else (None,*reversed(GRID))
            keeps={v:(base==c)&(score[:,c-1]>=v) for v in thresholds}
            adds={(q,s):_eligible(p,occupied,score,support,c,q,s,shift) if q is not None else np.zeros(len(base),bool) for q,s in product(rescues,(2,1))}
            for veto,rescue,minimum in product(thresholds,rescues,(2,1)):
                hit=keeps[veto]|adds[rescue,minimum]
                key=np.packbits(hit).tobytes()
                if key in seen:continue
                seen.add(key)
                r=ctx.check(hit)
                if r is None:continue
                gain=r["correct_gain"]
                # Prioritize worst-condition gain, total recovered correct,
                # then reduced error, then fewer altered labels.
                rank=(min(gain),sum(gain),r["error_reduction"],-r["removed_correct"],-r["added_negative"],-veto,rescue or 0.,minimum)
                candidates.append((rank,dict(veto=veto,rescue=rescue,support=minimum,shift_enabled=shift,selection=r)))
            candidates.sort(key=lambda a:a[0],reverse=True)
            family[str(c)]=[t for _,t in candidates[:MAX_TIERS]]
        out[method]=family
    return out

def audit_policies(p,base,occupied,score,support,frozen):
    """T6 only. Fixed priority first gate-selected passing candidate or
    unchanged reference. No recalibration, threshold tuning or E selection.
    """
    _trust_valid(p,score,support);out={};shift=_groups(p)["shift"]
    for method in VARIANTS:
        out[method]={}
        for c in CLASSES:
            ctx=RiskContext(p,base,c);checked=[]
            for t in frozen[method][str(c)]:
                r=ctx.check(_candidate_mask(p,base,occupied,score,support,c,t)) if (not t["shift_enabled"] or shift or t["rescue"] is None) else None
                checked.append({**t,"audit":r,"audit_pass":r is not None})
            pick=next((i for i,t in enumerate(checked) if t["audit_pass"]),None)
            out[method][str(c)]=dict(tiers=checked,selected=pick)
    return out

def decisions(p,base,occupied,score,support,policies):
    """Original positives may be vetoed but never relabeled. Conflicts
    remain rejected; only originally unoccupied windows may be recovered.
    The winner of the independent detector is the only rescue candidate.
    """
    _trust_valid(p,score,support);out={}
    for method in VARIANTS:
        d=base.copy()
        for c in CLASSES:
            row=policies[method][str(c)];i=row["selected"]
            if i is None:continue
            t=row["tiers"][i]
            if not t.get("audit_pass",False):continue
            hit=_candidate_mask(p,base,occupied,score,support,c,t)
            d[(base==c)&~hit]=-1;d[hit]=c
        if ((base>0)&(d>0)&(d!=base)).any() or ((base<0)&occupied&(d>0)).any():raise ValueError("Forbidden relabel or conflict.")
        out[method]=d
    return out
