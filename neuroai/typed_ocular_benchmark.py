"""Chronological direct multimodal Eye-BCI study, five previously unseen people.

Exact source hashes, optical clock fail-closed, frozen calibration and risk
selection before opening final sessions. No real-device policy changes.
"""
import argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import ocular_event_data as data, ocular_events as ev, typed_ocular as to, ocular_correction as oc, spatial_ocular as so, spatial_ocular_benchmark as b, identifiable_ocular as io
from .delayed_intent_benchmark import lock
ARMS=to.ARMS
POLICY=dict(version="6.0.0",dataset=data.DS,source_version=data.VER,people=data.PEOPLE,
    cohort="7/8/9 first three complete three-session participants after previous Eye-BCI experiments; 12/13 added after historical source tracking/clock QC, before any held motor scores; no participant excluded by model performance",
    partition="all session1 windows for shared ocular-confidence training; session2 trials0-19 tune,20-39 confirm; transfer fit only fixation/rest with optical labels, never imagery; personal motor heads fit session1, session2 halves risk select and confirm; day3 held, no target labels used in fitting",
    clock="BDF source + annotation JSON exact imagery sample match; sync Time starts at 1 ms; allow BDF whole-second end truncation only; anchor RecordingTimestamp AND LocalTimeStamp exact Tobii match; alternating fit/held clock checks max25ms and slope tolerance .998–1.002, no extrapolation; unusable optical = unknown",
    optical="Tobii 300 Hz nominal, binocular validity=0 with positive pupil; short bilateral validity=4 loss 60–400ms with >=80% valid binocular flanks => blink proxy, not video-confirmed; device saccade with binocular displacement >=20px, same sign and 1.8 dominant axis; <15px valid bilateral displacement ignored; ambiguous/large gaps excluded; positives fully in window plus flanks, clean >=90% valid without nearby events",
    preprocessing="per-window mean removal and line-padded 4:1 anti-aliasing; historical preflight exposed raw BDF DC offsets and zero-pad ringing; fixed before any held motor scores",
    correction="type-specific EOG-only confidence and lagged physical HEO transfer; candidate joint requires optical corroboration with temporal support; raw fallback for unknown or conflicting EOG, missing optical in joint, unconfirmed gain; v5.9 generic and fixed regression matched comparators",
    risk="per-person strict additional correct overall, no reduction in either direction, no raised error counts by direction or negative category, no newly false negative-task windows or newly wrong-direction trials, twice independently on historical halves. No deploy; offline exploratory; optical data never direction inputs",
    scope="cue fixation/rest proxy not guaranteed intentional idle; natural simultaneous target and eye event but no clean neural signal truth; author Blink peaks are secondary corroboration, optical dropout is not independent exact eyelid truth; actual ocular labels unknown on rejected windows.")
def join(a):return b.merge(a)
def sub(r,q):return b.subset(r,q)
def process(r,model):
    a={k:[] for k in (*ARMS,"valid","stats","lap","coupling")}
    for i in range(0,len(r["y"]),32):
        t=sub(r,slice(i,i+32));x,e=t["x"],t["e"];v,q,st=model.apply(t)
        # Raw-common EEG validity. Invalid corrected EEG falls back to raw;
        # no method may improve a metric by dropping difficult samples.
        raw=so.eeg_features(x,model.names,model.fs);common=np.isfinite(raw).all(1)
        a["valid"].append(common);a["stats"].append(st)
        l={};cou={}
        for k,z in v.items():
            f=so.eeg_features(z,model.names,model.fs);bad=common&~np.isfinite(f).all(1);z=z.copy();z[bad]=x[bad];f[bad]=raw[bad];f[~common]=np.nan
            a[k].append(f);l[k]=so.local_log_power(z,model.names,model.fs);l[k][~common]=np.nan
            u=np.full((len(x),2),np.nan)
            if q.any():
                u[q,0]=so.coupling(z[q],e[q],model.fs,np.array([s in ("Fp1","Fp2","F3","F4","Fz") for s in model.names]))
                u[q,1]=so.coupling(z[q],e[q],model.fs,np.array([s in so.MOTOR for s in model.names]))
            cou[k]=u
        a["lap"].append(l);a["coupling"].append(cou)
    z={k:np.concatenate(a[k]) for k in (*ARMS,"valid")}
    for k in ("stats","lap","coupling"):z[k]={j:np.concatenate([v[j] for v in a[k]]) for j in a[k][0]}
    return dict({k:v for k,v in r.items() if k not in ("x","e","mask")},**z)
def heads(r):
    q=r["valid"];y=r["y"][q]
    if set(y)!={0,1,2}:return None
    m={}
    for k in ARMS:
        s=StandardScaler().fit(r[k][q]);p=LogisticRegression(C=.1,class_weight="balanced",max_iter=500,random_state=0).fit(s.transform(r[k][q]),y);m[k]=(s,p)
    return m
def scores(r,m):
    out={};q=r["valid"]
    if m is None:return {k:np.full((len(q),3),np.nan) for k in ARMS}
    for k,(s,p) in m.items():
        z=np.full((len(q),3),np.nan);z[q]=p.predict_proba(s.transform(r[k][q]));out[k]=z
    return out
def commands(s):
    q=np.isfinite(s).all(1);a=np.nan_to_num(s)
    return np.where(q&(a[:,1:].max(1)>=.60)&(a[:,1:].max(1)>a[:,0]),np.argmax(a[:,1:],1)+1,0)
def trial_predictions(r,s):
    out={}
    for tr in np.unique(r["trial"]):
        q=(r["trial"]==tr)&(r["y"]>0)&np.isfinite(s).all(1)
        if q.sum()!=4 or len(set(r["y"][q]))!=1:continue
        c=int(r["y"][q][0]);p=int(commands(s[q].mean(0,keepdims=True))[0]);out[int(tr)]=(c,p)
    return out
def compare(r,raw,candidate):
    a,bb=commands(raw),commands(candidate);neg=(r["y"]==0)&r["valid"]
    new=int((neg&(bb!=0)&(bb!=a)).sum())
    ra,rb=trial_predictions(r,raw),trial_predictions(r,candidate)
    wrong=sum(1 for j,(c,p) in rb.items() if p not in (0,c) and (j not in ra or ra[j][1]!=p))
    x,y=b.metrics(r,raw),b.metrics(r,candidate)
    return dict(metrics=y,new_false_windows=new,new_wrong_trials=wrong,pass_risk=bool(b.not_worse(x,y) and new==0 and wrong==0))
def selection(r,s,candidates):
    res={k:compare(r,s["raw"],s[k]) for k in candidates}
    good=[k for k in res if res[k]["pass_risk"]]
    return max(good,key=lambda k:sum(res[k]["metrics"]["correct"])) if good else "raw",res
def report(r,s,model,selected):
    q=r["valid"];result={k:b.metrics(r,z) for k,z in s.items()};result["selected"]=result[selected]
    stats=r["stats"];bounds={k:float(np.max(stats[k])) for k in io.KEYS}
    fail=int(np.logical_or.reduce([stats[k]>v+1e-9 for k,v in zip(io.KEYS,(.10,.075,.10,.075,.25))]).sum())
    types={}
    for k in (-1,0,1,2,3):
        z=q&(r["opt"]==k);hand=z&(r["y"]>0);neg=z&(r["y"]==0)
        vals={}
        for arm,v in s.items():
            pred=commands(v);cp=r["coupling"][arm];vals[arm]=dict(correct_hand_windows=[int((hand&(r["y"]==j)&(pred==j)).sum()) for j in (1,2)],false_negative_task=int((neg&(pred>0)).sum()),coupling=[float(np.nanmedian(cp[z,i])) if np.isfinite(cp[z,i]).any() else None for i in range(2)])
        types[str(k)]=dict(windows=int(z.sum()),hand=[int((hand&(r["y"]==j)).sum()) for j in (1,2)],negative=int(neg.sum()),arms=vals)
    return dict(metrics=result,valid=int(q.sum()),windows=len(q),route=selected,maxima=bounds,bound_fail=fail,active={k:int(stats[k].sum()) for k in ("typed_eog_active","typed_joint_active")},types=types)
def run(out,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    hist={};train=[];tune=[];check=[]
    for p in data.PEOPLE:
        r,rmeta=data.record(p,1,prepare);h,hmeta=data.record(p,2,prepare)
        if hmeta["date"]<=rmeta["date"]:raise ValueError("Historical session order")
        a=sub(h,h["trial"]<20);z=sub(h,h["trial"]>=20);hist[p]=(r,a,z,hmeta["date"])
        train.append(r);tune.append(a);check.append(z)
        lock(out/f"eye-{p}-source-history.json",dict(day1=rmeta,day2=hmeta))
        print("HISTORY",p,rmeta["window_labels"],hmeta["window_labels"],rmeta["optical_pass"],hmeta["optical_pass"],flush=True)
    f,t,c=map(join,(train,tune,check));model=to.TypedOcular(data.NAMES,data.FS).fit(f,t,c)
    lock(out/"calibration.json",model.meta());print("CALIBRATION",model.meta(),flush=True)
    frozen={}
    for p,(r,a,z,date) in hist.items():
        tr=process(r,model);m=heads(tr);t=process(a,model);c=process(z,model)
        chosen,rs=selection(t,scores(t,m),("fixed","pooled","typed_eog","typed_joint"));allowed,rc=selection(c,scores(c,m),(chosen,))
        lock(out/f"eye-{p}-risk-history.json",dict(selected=chosen,authorized=allowed,selection=rs,confirmation=rc))
        frozen[p]=(m,allowed,date)
    # Freeze all historical routes before reading the final dates.
    lock(out/"freeze.json",dict(routes={str(p):v[1] for p,v in frozen.items()},calibration=model.meta()))
    del hist,train,tune,check,f,t,c,tr,r,a,z
    for p,(m,selected,date) in frozen.items():
        r,meta=data.record(p,3,prepare)
        if meta["date"]<=date:raise ValueError("Held date order")
        h=process(r,model);sc=scores(h,m);res=report(h,sc,model,selected);res["source"]=meta;res["confidence"]=model.conf.audit(to.features(r["e"],data.FS),r["opt"]);res["historical_route"]=selected
        lock(out/f"eye-{p}-held.json",res)
        print("HELD",p,res["windows"],res["valid"],meta["window_labels"],res["active"],selected,res["metrics"]["selected"]["correct"],res["bound_fail"],flush=True)
        cache=Path("data/ocular_v60/features");cache.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache/f"eye-{p}-held.npz",**{k:v for k,v in h.items() if not isinstance(v,dict)},**{f"{k}_{j}":a for k,v in h.items() if isinstance(v,dict) for j,a in v.items()},**{f"score_{k}":a for k,a in sc.items()})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.0.0"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.prepare)
