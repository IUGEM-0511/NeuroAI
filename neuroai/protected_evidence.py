"""v2.4 additive class-protected recovery, for offline research only.

No incremental observed false positives allowed on labeled gate AND audit
records, including external rest. This is not a statistical or safety bound.
A held-out expert is omitted from the proposal, not independently trained.
"""
from itertools import product
import numpy as np
from .adaptive_evidence import HISTORY, temporal_view
from .tiered_risk import CLASSES, TIERS, _groups, _hit, _stricter
from .risk_fusion import _validate, pack_records

EXPERTS=("geometry","fbcsp","tcn")
FUSIONS=("equal","fixed","quality")
RECOVERY=("risk_only","held_expert","separated")
METHODS=("matched_v22","temporal_only",*RECOVERY)
VERIFY_A=.50
VERIFY_Q=.40
# 1.5 s completed windows, spaced 0.5 s apart; lag 3 is nonoverlapping.
WINDOW_STRIDES=3

def packed_records(records, labeled=False):
    """Validate and synchronize evidence; preserve gaps and record separators."""
    if set(records)!=set(EXPERTS+FUSIONS):
        raise ValueError("Expected three distinct experts and three fusions.")
    out={}
    for k,r in records.items():
        if labeled:
            out[k]=pack_records(r)
        else:
            a,q,s,v,av,mv,m,ok=_validate(*(r[x] for x in ("a","q","strata","severity","active","votes","margin","ok")))
            out[k]=dict(a=a,q=q,strata=s,severity=v,active=av,votes=mv,margin=m,ok=ok)
    keys=("ok","strata","severity")+ (("truth","trial","group","record") if labeled else ())
    if any(not np.array_equal(p[key],out["equal"][key]) for p in out.values() for key in keys):
        raise ValueError("Evidence chronology mismatch.")
    return out

def _proposal(p,keys):
    first=p[keys[0]]
    a=np.stack([p[k]["a"] for k in keys],axis=1)
    q=np.stack([p[k]["q"] for k in keys],axis=1)
    aa=a.mean(1);qq=q.mean(1);top=np.sort(qq,axis=1)
    return {**first,"a":aa,"q":qq,"active":(a>=.5).sum(1),
            "votes":(q.argmax(2)==qq.argmax(1)[:,None]).sum(1),"margin":top[:,-1]-top[:,-2]}

def _configs(method):
    if method=="risk_only":
        return [(k,"",h) for k,h in product(FUSIONS,HISTORY)]
    if method=="held_expert":
        return [("+".join(k for k in EXPERTS if k!=v),v,h) for v,h in product(EXPERTS,HISTORY)]
    if method=="separated":
        return [(k,v,h) for k,v in (("geometry","fbcsp"),("fbcsp","geometry")) for h in HISTORY]
    raise ValueError("Unknown recovery method.")

def verifier_mask(p,klass,lag):
    """The verifier supports activity AND the same class. Earlier evidence
    traverses only uninterrupted, same-quality, non-gross full chronology.
    Lag is in full-window strides, not a compressed valid-window index.
    """
    if lag<0:raise ValueError("Negative verification lag.")
    ok=p["ok"];s=np.full(len(ok),-2,int);s[ok]=p["strata"]
    h=np.zeros(len(ok),bool)
    h[ok]=(p["a"]>=VERIFY_A)&(p["q"].argmax(1)+1==klass)&(p["q"][:,klass-1]>=VERIFY_Q)&(p["strata"]>=0)
    if not lag:return h
    result=np.zeros(len(ok),bool)
    if lag>=len(ok):return result
    result[lag:]=h[:-lag]&(s[lag:]>=0)
    for i in range(1,lag+1):
        result[lag:]&=s[lag:]==s[lag-i:len(s)-i]
    return result

def _views(p,method):
    for key,ver,h in _configs(method):
        proposal=p[key] if key in p else _proposal(p,key.split("+"))
        # Separately windowed spatial experts: previous verifier ends no
        # later than the start of the earliest pooled proposal window.
        lag=WINDOW_STRIDES+h-1 if method=="separated" else 0
        yield (key,ver,h),temporal_view(proposal,h),lag

def _mask(p,view,klass,policy,lag):
    hit=_hit(view,klass,policy)
    if policy["verifier"]:
        hit&=verifier_mask(p[policy["verifier"]],klass,lag)
    return hit

def _negative(p,c):
    # All quality-valid labeled task negatives, including minority classes
    # and sparse strata, plus all valid rest windows (including rare records).
    return p["ok"] & (((p["group"]<3)&(p["truth"]>=0)&(p["truth"]!=c)) | (p["group"]>=3))

def evidence_counts(hit,p,c):
    y=p["truth"];g=p["group"];ok=p["ok"]
    return dict(idle=int((hit&ok&(y==0)).sum()),rest=int((hit&ok&(g>=3)).sum()),
        wrong_by_true={str(k):int((hit&ok&(y==k)).sum()) for k in CLASSES if k!=c},
        correct_by_condition=[int((hit&ok&(y==c)&(g==k)).sum()) for k in range(3)],
        unlabeled=int((hit&ok&(g<3)&(y<0)).sum()))

def zero_risk(counts):
    return counts["idle"]==0 and counts["rest"]==0 and not any(counts["wrong_by_true"].values())

def _grid(shift):
    for a,q,m,d in product((.50,.65,.80,.90,.95,.98),(.40,.50,.65,.80,.90),(0.,.10),(1,2)):
        yield dict(enabled=True,activity=a,confidence=q,slope=.10,votes=0,margin=m,dwell=d,shift_enabled=shift)

def _baseline_hits(p,family,audited):
    hits=np.zeros((4,len(p["equal"]["ok"])),bool)
    for c in CLASSES:
        row=family[str(c)]
        if audited:
            i=row["selected"]
            if i is None:continue
            pol=row["tiers"][i]
            if not pol.get("audit_pass",False):continue
        else:pol=row[0]
        hits[c-1]=_hit(temporal_view(p[pol["fusion"]],pol["history"]),c,pol)
    return hits

def select_recovery(records,baseline):
    """Gate-only search. Zero negative candidate windows for each emitted
    class independent of the baseline's later audit outcome. Rank by
    worst-condition recovered recall, then mean, then total correct.
    Freeze two nested fallback thresholds before opening the audit set.
    """
    p=packed_records(records,labeled=True);ref=p["equal"];g=_groups(ref)
    base=_baseline_hits(p,baseline,audited=False).any(0)
    result={}
    for method in RECOVERY:
        views=list(_views(p,method));family={}
        for c in CLASSES:
            neg=_negative(ref,c);cells=g["cells"][c];best=None
            for (key,ver,h),view,lag in views:
                confirm=verifier_mask(p[ver],c,lag) if ver else np.ones(len(base),bool)
                for pol in _grid(g["shift"]):
                    hit=_hit(view,c,pol)&confirm
                    if not hit.any() or hit[neg].any():continue
                    rates=[float((hit[ix]&~base[ix]).mean()) for ix in cells]
                    total=sum(int(hit[ix].sum()) for ix in cells)
                    if total==0:continue
                    # Reject arbitrary ties favoring complexity.
                    rank=(min(rates),float(np.mean(rates)),total,-h,-pol["dwell"],pol["activity"],pol["confidence"],pol["margin"])
                    if best is None or rank>best[0]:
                        best=(rank,{**pol,"proposal":key,"verifier":ver,"history":h,"lag":lag})
            if best is None:
                family[str(c)]=[];continue
            primary=best[1];view=next(v for cfg,v,l in views if cfg==(primary["proposal"],primary["verifier"],primary["history"]))
            tiers=[]
            for i,name in enumerate(TIERS):
                pol=_stricter(primary,i);counts=evidence_counts(_mask(p,view,c,pol,pol["lag"]),ref,c)
                if not zero_risk(counts):raise ValueError("Selection protection violated.")
                tiers.append({**pol,"tier":name,"selection":counts})
            family[str(c)]=tiers
        result[method]=family
    return result

def audit_recovery(policies,records):
    """No new search. First prespecified zero-negative supported tier with
    positive labeled evidence, or off. Same audit evaluates all alternatives.
    """
    p=packed_records(records,labeled=True);ref=p["equal"];g=_groups(ref);out={}
    for method in RECOVERY:
        views={cfg:(v,lag) for cfg,v,lag in _views(p,method)}
        out[method]={}
        for c in CLASSES:
            tiers=policies[method][str(c)];checked=[]
            if tiers and tuple(t["tier"] for t in tiers)!=TIERS:raise ValueError("Unexpected tier family.")
            for t in tiers:
                view,lag=views[(t["proposal"],t["verifier"],t["history"])]
                if t["lag"]!=lag:raise ValueError("Verifier lag changed.")
                counts=evidence_counts(_mask(p,view,c,t,lag),ref,c)
                passed=bool(t["enabled"] and (not t["shift_enabled"] or g["shift"]) and zero_risk(counts) and sum(counts["correct_by_condition"])>0)
                checked.append({**t,"audit":counts,"audit_pass":passed})
            pick=next((i for i,t in enumerate(checked) if t["audit_pass"]),None)
            out[method][str(c)]=dict(tiers=checked,selected=pick)
    return out

def _emit(hits):
    count=hits.sum(0);d=np.full(len(count),-1,int);one=count==1
    d[one]=hits[:,one].argmax(0)+1
    return d,count

def decisions(records,baseline,recovery):
    """Never overwrite an approved baseline label or resolve its conflict.
    Rescue masks are audited class-by-class; competing rescues abstain.
    Labels are research classifications, not real commands.
    """
    p=packed_records(records);out={}
    for key in ("matched_v22","temporal_only"):
        d,count=_emit(_baseline_hits(p,baseline[key],audited=True))
        out[key]=(d,int((count>1).sum()))
        if key=="matched_v22":base=d;busy=count>0;conflicts=int((count>1).sum())
    for method in RECOVERY:
        views={cfg:(v,lag) for cfg,v,lag in _views(p,method)}
        hits=np.zeros((4,len(base)),bool)
        for c in CLASSES:
            row=recovery[method][str(c)];i=row["selected"]
            if i is None:continue
            t=row["tiers"][i]
            if not t.get("audit_pass",False):continue
            view,lag=views[(t["proposal"],t["verifier"],t["history"])]
            if t["lag"]!=lag:raise ValueError("Verifier lag changed.")
            hits[c-1]=_mask(p,view,c,t,lag)&~busy
        extra,count=_emit(hits);d=base.copy();d[extra>0]=extra[extra>0]
        out[method]=(d,conflicts+int((count>1).sum()))
    return out
