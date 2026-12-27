"""v6.9 offline same-phase discrimination; label metadata never enters scoring.

Availability is a measurement gate only. Phase labels are used for historical
training/validation and retrospective diagnostics, not as features. No
window-level mixing of relative and absolute scores.
"""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import rhythm_alignment as ra, baseline_reliability as br, cognitive_evidence as ce

MODES=("abs","event","rolling","focal")
BUDGET=10
MIN_GROUPS=6
MIN_GAIN=.025
MIN_COVERAGE=.75
MAX_GAP=.15
MAX_DISTANCE=3.

def active(r):
    """Same-phase active task assignment, never pre-cue/rest-as-target shortcut.
    Feet/both-hand imagery is non-target, NOT nonmotor cognition."""
    return np.isin(r["kind"],("hand","feet","both_hands","word","subtraction","navigation"))&np.isin(r["phase"],range(4))

def matched_phase(r,b,c,minimum=MIN_GROUPS):
    """Macro AUC within person and phase; each group once per phase.
    No cross-person or cross-phase ranking. No eligible strata => undefined."""
    r0=ce.subset(r,active(r));b=np.asarray(b)[active(r)];c=np.asarray(c)[active(r)]
    q=np.isfinite(b)&np.isfinite(c);rows=[]
    for domain in np.unique(r0["domain"]):
        for p in np.unique(r0["person"][r0["domain"]==domain]):
            for ph in range(4):
                z=q&(r0["domain"]==domain)&(r0["person"]==p)&(r0["phase"]==ph)
                yy,x=br.group_means(ce.subset(r0,z),np.c_[b[z],c[z]])
                n=[int((yy==k).sum()) for k in (0,1)]
                if min(n)<minimum:continue
                rows.append(dict(domain=str(domain),person=int(p),phase=ph,groups=n,baseline=ra.auc(yy,x[:,0]),auc=ra.auc(yy,x[:,1])))
    person=[]
    for key in sorted(set((x["domain"],x["person"]) for x in rows)):
        a=[x for x in rows if (x["domain"],x["person"])==key]
        person.append((np.mean([v["baseline"] for v in a]),np.mean([v["auc"] for v in a])))
    if not person:return dict(common=int(q.sum()),strata=0,people=0,baseline=None,auc=None,gain=None,details=rows)
    base,new=np.mean(person,0)
    return dict(common=int(q.sum()),strata=len(rows),people=len(person),baseline=float(base),auc=float(new),gain=float(new-base),details=rows)

def phase_coverage(r,valid):
    """Predeclared coverage in both classes across each phase; never use held
    labels to choose a mode. All active windows remain in risk denominators."""
    valid=np.asarray(valid,bool);out=[];passed=True
    for ph in range(4):
        n=[];available=[]
        for label in (False,True):
            q=active(r)&(r["phase"]==ph)&((r["y"]>0)==label)
            n.append(int(q.sum()));available.append(int((q&valid).sum()))
        if min(n)<MIN_GROUPS:passed=False;cov=[a/b if b else None for a,b in zip(available,n)]
        else:
            cov=[a/b for a,b in zip(available,n)]
            passed=passed and min(cov)>=MIN_COVERAGE and abs(cov[0]-cov[1])<=MAX_GAP
        out.append(dict(phase=ph,n=n,available=available,coverage=cov))
    return bool(passed),out

def prior_split(r):
    """Whole chronological first-date groups, 60% fit / 40% validation.
    At least two seconds of raw-time embargo for adjacent reference windows."""
    if len(np.unique(r["record"]))!=1:raise ValueError("single first date required")
    t=np.unique(r["trial"]);cut=t[int(.6*len(t))]
    a=ce.subset(r,r["trial"]<cut);v=ce.subset(r,r["trial"]>=cut)
    if not len(a["y"]) or not len(v["y"]) or a["start"].max()+3>v["start"].min():
        raise ValueError("chronological reference overlap")
    return a,v

def feature(r,mode,key):
    if mode=="focal":
        x=r["abs_"+key];n=x.shape[1]//24
        # 8–12 and 14–28 Hz measured bins from the original 6–30 Hz features.
        idx=np.concatenate([np.arange(a*n,b*n) for a,b in ((1,3),(4,11))])
        return x[:,np.r_[idx,idx+12*n]]
    if mode not in ("abs","event","rolling"):raise ValueError("mode")
    return r[mode+"_"+key]

def ref_parts(r,mode,key):
    a=br.reference(r,mode,key)
    d=r.get("refdiff_"+mode+"_"+key)
    v=np.full_like(a,np.nan) if d is None else br.log_bands(d)
    return a,v

def robust(x,floor):
    q=np.isfinite(x).all(1);x=x[q]
    if len(x)<MIN_GROUPS:return None
    med=np.median(x,0);mad=np.maximum(floor,1.4826*np.median(abs(x-med),0))
    return med,mad

def fit_reference(r,key):
    out={}
    for mode in ("event","rolling"):
        a,d=ref_parts(r,mode,key)
        # Fit unlabelled reference statistics from earlier active trials,
        # without looking at class or held decision windows.
        # Event means repeat four times per trial; use one at each preceding
        # reference end. No class labels are used.
        end=r["ref_"+mode+"_end"]
        q=active(r);idx=np.flatnonzero(q)
        keys=np.array([f"{rec}:{t}:{e:.9f}" for rec,t,e in zip(r["record"][q],r["trial"][q],end[q])])
        _,ids=np.unique(keys,return_index=True)
        out[mode]=(robust(a[idx[ids]],.30),robust(d[idx[ids]],.15))
    return out

def reference_gate(r,mode,key,profile):
    a,d=ref_parts(r,mode,key);m,t=profile[mode]
    valid=np.isfinite(a).all(1)&np.isfinite(d).all(1)
    plausible=np.zeros(len(a),bool);stationary=plausible.copy()
    if m is not None:plausible=valid&(np.max(abs(a-m[0])/m[1],1)<=MAX_DISTANCE)
    if t is not None:stationary=valid&(np.max((d-t[0])/t[1],1)<=MAX_DISTANCE)
    return plausible&stationary,dict(measured=valid,plausible=plausible,stationary=stationary)

def fit_weights(r):
    """Equal class mass in every participant/phase stratum with both classes.
    Within each class equal task-kind mass, then equal trial/condition groups."""
    y=r["y"]>0;w=np.zeros(len(y))
    for d in np.unique(r["domain"]):
        for p in np.unique(r["person"][r["domain"]==d]):
            for ph in range(4):
                q=(r["domain"]==d)&(r["person"]==p)&(r["phase"]==ph)
                if not (q&y).any() or not(q&~y).any():continue
                for label in (False,True):
                    z=q&(y==label);kinds=np.unique(r["kind"][z])
                    for kind in kinds:
                        t=z&(r["kind"]==kind);keys=set(zip(r["record"][t],r["trial"][t]))
                        for rec,tr in keys:
                            v=t&(r["record"]==rec)&(r["trial"]==tr);w[v]=1/(len(kinds)*len(keys)*v.sum())
    return w

class Head:
    def __init__(self,mode,key):self.mode=mode;self.key=key
    def fit(self,r):
        x=feature(r,self.mode,self.key);q=active(r)&np.isfinite(x).all(1)
        rr=ce.subset(r,q);w=fit_weights(rr);x=x[q];y=rr["y"]>0;z=w>0
        if not z.any() or len(np.unique(y[z]))!=2:raise ValueError("no same-phase training support")
        w=w[z]*z.sum()/w[z].sum()
        self.scale=StandardScaler().fit(x[z],sample_weight=w)
        self.clf=LogisticRegression(C=.06,max_iter=600,random_state=69).fit(self.scale.transform(x[z]),y[z],sample_weight=w)
        return self
    def mean_groups(self,r,label):
        x=feature(r,self.mode,self.key);q=active(r)&((r["y"]>0)==label)
        # Fixed quotas, selected before signal quality. Alternate negative
        # kinds to avoid spending entire calibration on one competing task.
        keys={}
        for i in np.flatnonzero(q):
            k=(str(r["record"][i]),int(r["trial"][i]));a=str(r["kind"][i]);keys.setdefault(a,[])
            if k not in keys[a]:keys[a].append(k)
        chosen=[]
        for j in range(BUDGET):
            for a in sorted(keys):
                if j<len(keys[a]) and len(chosen)<BUDGET:chosen.append(keys[a][j])
        means=[]
        for rec,tr in chosen:
            z=q&(r["record"]==rec)&(r["trial"]==tr)&np.isfinite(x).all(1)
            if z.any():means.append(self.scale.transform(x[z]).mean(0))
        return means,len(chosen)
    def profile(self,cal):
        neg,n=self.mean_groups(cal,False);pos,m=self.mean_groups(cal,True)
        counts=[len(neg),len(pos)];audit=dict(selected=[n,m],usable=counts,changed=False)
        if min(counts)<MIN_GROUPS:return None,audit
        a,b=np.mean(neg,0),np.mean(pos,0);c=self.clf.coef_[0];shrink=sum(counts)/(sum(counts)+40.)
        target=(b-a)/max(np.linalg.norm(b-a),1e-12)*np.linalg.norm(c)
        coeff=(1-shrink)*c+shrink*target
        offset=shrink*np.clip((a+b)/2,-2.,2.)
        return (offset,coeff,float((1-shrink)*self.clf.intercept_[0])),dict(audit,changed=True)
    def predict(self,r,cal=None):
        x=feature(r,self.mode,self.key);q=np.isfinite(x).all(1);s=np.full(len(x),np.nan)
        p,a=(None,{"changed":False}) if cal is None else self.profile(cal)
        if q.any():
            v=self.scale.transform(x[q]);s[q]=expit(self.clf.decision_function(v) if p is None else (v-p[0])@p[1]+p[2])
        return s,a
    def metadata(self):
        return dict(mean=self.scale.mean_.tolist(),scale=self.scale.scale_.tolist(),coeff=self.clf.coef_[0].tolist(),intercept=float(self.clf.intercept_[0]))

def fit(r):
    return {(m,k):Head(m,k).fit(r) for m in MODES for k in ("motor","pair","cognitive","lite") if k in ("motor","pair") or m in ("abs","focal")}

def arm_scores(st,models,early,r,key,stage,profile):
    source=br.source_stage(st,r,stage);out={"source":source};quality={};audits={}
    for mode in MODES:
        h=models[(mode,key)]
        for label,cal in (("global",None),("personal",early)):
            tag=mode+"_"+label
            score,au=h.predict(r,cal)
            if mode in ("event","rolling"):
                q,_=reference_gate(r,mode,key,profile);score=np.where(q,score,np.nan)
            # Never replace an unavailable relative window with absolute.
            out[tag]=score;quality[tag]=np.isfinite(score);audits[tag]=au
    return out,quality,audits

def select(st,models,early,v,key,stage,profile):
    s,q,a=arm_scores(st,models,early,v,key,stage,profile);audit={};allowed=[]
    for mode in q:
        coverage,detail=phase_coverage(v,q[mode]);m=matched_phase(v,s["source"],s[mode])
        relative=mode.startswith(("rolling","event"))
        vsabs=matched_phase(v,s["abs_personal"],s[mode]) if relative else None
        # Earlier and validation effects from identical task phases.
        stable=True
        if relative:
            rawmode=mode.split("_")[0]
            if key in ("motor","pair"):
                e=br.effects(ce.subset(early,active(early)),rawmode,key)
                vv=br.effects(ce.subset(v,active(v)),rawmode,key);stable=bool(br.stability(e,vv).any())
            else:stable=False # evidence stability only defined for central measured channels
        eligible=coverage and m["gain"] is not None and m["gain"]>=MIN_GAIN and (not relative or (stable and vsabs["gain"] is not None and vsabs["gain"]>=MIN_GAIN))
        if stage=="cognitive":
            # No new negative support on the same validation windows and no
            # decrease in actual hand support, not just aggregate accuracy.
            common=np.isfinite(s["source"])&np.isfinite(s[mode])&active(v)
            extra=int((common&(v["y"]==0)&(s[mode]>=.5)&(s["source"]<.5)).sum())
            lost=int((common&(v["y"]>0)&(s[mode]<.5)&(s["source"]>=.5)).sum())
            eligible=eligible and extra==lost==0
        else:extra=lost=None
        audit[mode]=dict(phase_coverage=detail,coverage_pass=coverage,metric=m,versus_absolute=vsabs,stable=stable,
                         new_negative_support=extra,lost_hand_support=lost,eligible=bool(eligible),calibration=a[mode])
        if eligible:allowed.append((m["gain"],mode))
    return max(allowed)[1] if allowed else "source",audit

def predict(st,models,early,v,r):
    if len(set(early["record"])&set(r["record"])) or len(set(v["record"])&set(r["record"])):raise ValueError("held record leakage")
    if early["session"].max()>=r["session"].min() or v["session"].max()>=r["session"].min():raise ValueError("held chronology")
    if len(set(early["person"]))!=1 or set(early["person"])!=set(v["person"]) or set(early["person"])!=set(r["person"]) or set(early["domain"])!=set(v["domain"]) or set(early["domain"])!=set(r["domain"]):raise ValueError("identity")
    if set(early["record"])&set(v["record"]):
        if set(zip(early["record"],early["trial"]))&set(zip(v["record"],v["trial"])) or early["start"].max()+3>v["start"].min():raise ValueError("early/validation raw-time overlap")
    elif early["session"].max()>=v["session"].min():raise ValueError("early/validation chronology")
    score={};audit={};for_keys={}
    for stage,key in (("motor",br.relevant_key(v,early)),("cognitive","cognitive" if np.isfinite(early["abs_cognitive"]).all(1).mean()>=.75 else "lite")):
        profile=fit_reference(early,key) if stage=="motor" else None
        # Cognitive branch trains absolute/focal evidence only; central
        # reference diagnostics cannot validate frontal/occipital six-channel features.
        if stage=="cognitive":
            def absolute(r0):
                source=br.source_stage(st,r0,stage);s={"source":source}
                for mode in ("abs","focal"):
                    for label,cal in (("global",None),("personal",early)):
                        s[mode+"_"+label]=models[(mode,key)].predict(r0,cal)[0]
                return s
            sv=absolute(v);s=absolute(r);eligible=[];a={}
            for m,x in sv.items():
                if m=="source":continue
                q=np.isfinite(x);passed,cover=phase_coverage(v,q);metric=matched_phase(v,sv["source"],x)
                com=q&np.isfinite(sv["source"])&active(v)
                extra=int((com&(v["y"]==0)&(x>=.5)&(sv["source"]<.5)).sum())
                lost=int((com&(v["y"]>0)&(x<.5)&(sv["source"]>=.5)).sum())
                ok=passed and metric["gain"] is not None and metric["gain"]>=MIN_GAIN and extra==lost==0
                a[m]=dict(phase_coverage=cover,metric=metric,extra=extra,lost=lost,eligible=bool(ok))
                if ok:eligible.append((metric["gain"],m))
            choice=max(eligible)[1] if eligible else "source"
            same,neg,clamp,ca=br.cognitive(st,r,early);score["cognitive_same_head"]=same;score["cognitive_negative_only"]=neg;score["cognitive_clamp"]=clamp
        else:
            choice,a=select(st,models,early,v,key,stage,profile)
            s,_,_=arm_scores(st,models,early,r,key,stage,profile)
            diag={}
            for mode in ("event","rolling"):
                both,d=reference_gate(r,mode,key,profile)
                diag[mode]={k:phase_coverage(r,q)[1] for k,q in dict(d,joint=both).items()}
            for_keys=diag
        score.update({stage+"_"+k:x for k,x in s.items()});score[stage+"_selected"]=s[choice]
        audit[stage]=dict(choice=choice,key=key,validation=a)
    score["direction"]=br.source_stage(st,r,"direction")
    audit["references"]=for_keys
    return score,audit
