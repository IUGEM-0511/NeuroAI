"""Historical grouped fit/calibration; independent v4.2 audit with frozen thresholds."""
import argparse,json,time
from pathlib import Path
import numpy as np
from . import cognitive_intent as ci
from . import cognitive_data as nd
from . import continuous_rest_data as d
from . import continuous_rest_benchmark as b
from . import continuous_intent as old
from . import continuous_soft as soft
from . import fewshot_benchmark as v39
from . import fewshot_personal as f
from . import autonomous_data as ad

POLICY=dict(version="4.2.0",model="C3/Cz/C4 short and long logistic heads with grouped-balanced weights",short=1.5,long=3,hop=.5,
            fit="PROTEUS sorted first 6 (Graz/BH), Dortmund first 10 earlier rest post, Pan first 8 sorted numeric day2",
            calibration="PROTEUS next 2, Dortmund next 10, disjoint from training; choose candidate from fixed grid within per-condition old strict budget",
            historical_audit="PROTEUS last 2, Dortmund previous exploratory 10, Pan remaining 6",
            new_audit=nd.COUNTS,new_data_only_audit=True,grid=[.45,.55,.65,.75,.85,.95,1.01],
            target="motion evidence not a hardware command; direction retained from shared 9-channel model only where genuine channels exist",
            attention="mask entire target/response events plus 1 second margin; proxy for non-action, not proof of absent intent",
            speech="preprocessed short utterance trials: exact 1.5s only, no synthetic continuation",
            release=False)
def participants(z):return sorted({p for p,k in z},key=lambda p:int(''.join(x for x in p if x.isdigit())))
def legacy():
    groups={n:d.records(n) for n in ("proteus","proteus_bh","dortmund","dortmund_holdout","pan")}
    tasks=[]
    for n in ("proteus","proteus_bh","pan"):
        rr=d.rows(n)
        for (p,k),z in groups[n].items():
            if k.startswith("rest"):continue
            ev=nd.read_tsv(d.fetch(n,rr[p,k][3]))
            mapping={"left_hand":1,"right_hand":2} if n=="pan" else {"mi":3,"sub":4,"word":5}
            y,t,on=nd.event_labels(z["end"],ev,mapping,1.5)
            yl,tl,_=nd.event_labels(z["end"],ev,mapping,3.)
            if n=="pan":
                prefix=[x for x in ev if x["trial_type"] in mapping][:20];cut=float(prefix[-1]["onset"])+float(prefix[-1]["duration"])
                q=z["end"]>=cut+3
                y[~q]=-1;t[~q]=-1;yl[~q]=-1
            else:
                q=z["y"]>=0
                if not np.array_equal(yl[q],z["y"][q]):raise ValueError("Recovered timing mismatch")
            tasks.append(dict(z=z,person=p,kind=k,domain=n,y=y,trial=t,on=on,yl=yl))
    rest=[]
    for n in ("dortmund","dortmund_holdout"):
        for p in participants(groups[n]):
            for s in ("open","closed"):
                z=b.section(groups[n][p,s+"_post"],0,180)
                rest.append(dict(z=z,person=p,kind=s,domain=n,y=np.zeros(len(z["end"]),int)))
    return groups,tasks,rest
def stage(x):
    return np.where(np.isin(x,(1,2,3)),1,np.where(np.isin(x,(0,4,5)),0,-1))
def fit(tasks,rest,train_pro,train_pan,train_dor):
    records=[r for r in tasks if (r["domain"] in ("proteus","proteus_bh") and r["person"] in train_pro) or (r["domain"]=="pan" and r["person"] in train_pan)]
    records += [r for r in rest if r["domain"]=="dortmund" and r["person"] in train_dor]
    x=[[],[]];y=[[],[]];g=[[],[]]
    for r in records:
        z=r["z"];q=z["ok"];fc=ci.central(z["c"][q]);feats=ci.window_features(fc)
        for j in range(2):
            yy=stage((r["y"] if j==0 else r.get("yl",r["y"]))[q]);v=yy>=0
            if not v.any():continue
            x[j].append(feats[j][v]);y[j].append(yy[v]);name=("proteus" if r["domain"].startswith("proteus") else r["domain"])+":"+r["person"]
            g[j].extend([name]*int(v.sum()))
    heads=[ci.Head(np.concatenate(x[j]),np.concatenate(y[j]),g[j]) for j in range(2)]
    info=[dict(frames=sum(len(v) for v in y[j]),positive=int(np.concatenate(y[j]).sum()),people=len(set(g[j]))) for j in range(2)]
    return heads,info
def score(heads,r):
    z=r["z"];ok=z["ok"];a=np.full(len(ok),np.nan);l=a.copy()
    if ok.any():
        x,w=ci.window_features(ci.central(z["c"][ok]));a[ok]=heads[0].score(x);l[ok]=heads[1].score(w)
    return dict(r,short=a,long=l,ok=ok,end=z["end"])
def prior(source,r,groups,profiles):
    z=r["z"];n=r["domain"];p=r["person"]
    if n=="pan":
        oldr=ad.load("pan",int(p),2,ad.rows("pan")[int(p),2]);pr=None;ref,refok=oldr["ref"],oldr["ref_ok"]
    else:
        key=("proteus" if n.startswith("proteus") else n,p)
        if key not in profiles:
            dat=groups[key[0]]
            states={s:dat[p,"rest_"+s] if key[0]=="proteus" else dat[p,s+"_pre"] for s in ("open","closed")}
            profiles[key]=b.profile(source,states)
        pr=profiles[key];ref,refok=pr.ref,pr.ref_ok
    q=old.commands(source,z,ref,refok,pr)
    strict="persist2" if n=="pan" else "score_persist2"
    return dict(r,shared=q["motion"]["shared"]>0,strict=q["motion"][strict]>0,shared_hand=q["hand"]["shared"],strict_hand=q["hand"][strict],
                profile_valid=bool(pr and pr.ready))
def predict(r,kind,t):
    if kind=="short":return r["ok"]&(r["short"]>=t.short)
    if kind=="long":return r["ok"]&(r["long"]>=t.long)
    return ci.fuse(r["short"],r["long"],r["ok"],r["end"],t)[0]
def summary(r,active,hand=None):
    y=r["y"];end=r["end"];out={}
    if "trial" not in r:
        q=y==0
        return dict(seconds=float(q.sum()*.5),frames=int(q.sum()),false_frames=int((q&active).sum()),episodes=ci.episode_count(active,end,q),
                    hand_frames=int((q&(hand>0)).sum()) if hand is not None else None,hand_episodes=ci.episode_count(hand>0,end,q) if hand is not None else None)
    for cls in sorted(set(y[y>=0])):
        trial=r["trial"];q=y==cls;ids=np.unique(trial[q]);hits=0;lat=[];hf=0;hw=0
        for j in ids:
            mask=q&(trial==j);a=np.flatnonzero(mask&active)
            if len(a):hits+=1;lat.append(float(end[a[0]]-r["on"][a[0]]))
            if hand is not None:
                ix=np.flatnonzero(mask&(hand>0))
                if len(ix):
                    hf+=1
                    if cls in (1,2) and hand[ix[0]]!=cls:hw+=1
        out[str(cls)]=dict(trials=len(ids),hits=hits,latencies=lat,hand_trials=hf if hand is not None else None,wrong_hand_first=hw if hand is not None else None,
                            frames=int(q.sum()),active_frames=int((q&active).sum()),episodes=ci.episode_count(active,end,q))
    return out
def costs(rows,kind,t=None):
    # Compare on the same 1.5-second eligible trial timeline, with previous
    # samples only. Negative task class 4/5 and rest each get separate budgets.
    risk={};recall=0
    for r in rows:
        if kind=="strict":a=r["strict"];h=r["strict_hand"]
        else:a=predict(r,kind,t);h=np.where(a,r["shared_hand"],-1)
        m=summary(r,a,h)
        if "trial" not in r:
            key="rest_"+r["kind"];vals=(m["episodes"],m["hand_episodes"],m["hand_frames"],m["false_frames"])
            for i,v in enumerate(vals):risk[key+str(i)]=risk.get(key+str(i),0)+v
        else:
            for c,s in m.items():
                if c in ("1","2","3"):recall+=s["hits"]
                else:
                    for i,v in enumerate((s["hits"],s["hand_trials"],s["episodes"],s["active_frames"])):
                        key=c+str(i);risk[key]=risk.get(key,0)+v
    return recall,risk
def calibrate(rows):
    base=costs(rows,"strict")[1];grid=POLICY["grid"];results={}
    for kind in ("short","long","fusion"):
        if kind=="short":choices=[ci.Threshold(t,1.01,t) for t in grid]
        elif kind=="long":choices=[ci.Threshold(1.01,t,1.01) for t in grid]
        else:choices=[ci.Threshold(s,l,min(1.01,s+.1)) for s in grid for l in grid]
        best=None
        for t in choices:
            recall,risks=costs(rows,kind,t)
            if any(v>base.get(k,0) for k,v in risks.items()):continue
            rank=(recall,-sum(risks.values()),t.short+t.long)
            if best is None or rank>best[0]:best=(rank,t,risks)
        if best is None:raise ValueError("Missing abstain candidate")
        results[kind]=dict(threshold=vars(best[1]),calibration_hits=best[0][0],risk=best[2])
    return dict(baseline_risk=base,selected=results)
def metrics(rows,selected,with_prior=True):
    out=[]
    for r in rows:
        result={}
        for k,th in selected.items():
            a=predict(r,k,ci.Threshold(**th["threshold"]))
            result[k]=summary(r,a,np.where(a,r["shared_hand"],-1) if with_prior else None)
        if with_prior:
            for k in ("shared","strict"):result[k]=summary(r,r[k],r[k+"_hand"])
        out.append(dict(person=r["person"],domain=r["domain"],kind=r["kind"],valid=int(r["ok"].sum()),methods=result))
    return out
def agg(rows):
    out={}
    for method in rows[0]["methods"]:
        vals=[r["methods"][method] for r in rows]
        if "seconds" in vals[0]:
            s=sum(v["seconds"] for v in vals);e=sum(v["episodes"] for v in vals)
            he=[v["hand_episodes"] for v in vals];hf=[v["hand_frames"] for v in vals]
            out[method]=dict(seconds=s,frames=sum(v["frames"] for v in vals),false_frames=sum(v["false_frames"] for v in vals),episodes=e,episodes_per_hour=3600*e/s if s else None,
                             hand_frames=sum(hf) if hf[0] is not None else None,hand_episodes=sum(he) if he[0] is not None else None,
                             hand_episodes_per_hour=3600*sum(he)/s if s and he[0] is not None else None)
        else:
            out[method]={}
            for cls in sorted({c for v in vals for c in v}):
                v=[x[cls] for x in vals if cls in x];lat=[a for x in v for a in x["latencies"]]
                out[method][cls]=dict(trials=sum(x["trials"] for x in v),hits=sum(x["hits"] for x in v),median_latency=float(np.median(lat)) if lat else None,
                    hand_trials=sum(x["hand_trials"] for x in v) if v[0]["hand_trials"] is not None else None,
                    wrong_hand_first=sum(x["wrong_hand_first"] for x in v) if v[0]["wrong_hand_first"] is not None else None,
                    frames=sum(x["frames"] for x in v),active_frames=sum(x["active_frames"] for x in v),episodes=sum(x["episodes"] for x in v))
    return dict(people=len({r["person"] for r in rows}),records=len(rows),methods=out)
def new_audit(heads,selected):
    rows=[];speech=[]
    for name in nd.RELEASES:
        for z in nd.records(name):
            if name=="speech":
                ok=z["ok"];s=np.full(len(ok),np.nan);s[ok]=heads[0].score(ci.short_features(z["short"][ok]))
                speech.append(dict(person=z["person"],trials=len(ok),valid=int(ok.sum()),false_short=int(np.sum(ok&(s>=selected["short"]["threshold"]["short"]))),
                    above_fusion_short=int(np.sum(ok&(s>=selected["fusion"]["threshold"]["short"])))))
                continue
            a,l=ci.heads_score(heads,z["c"],z["ok"])
            if name=="leeuwis":r=dict(z,short=a,long=l)
            else:r=dict(z,short=a,long=l,y=np.where(z["mask"],0,-1),domain=name+("_rest" if name=="arithmetic" and "_task-rest" in z["kind"] else "_math" if name=="arithmetic" else ""))
            rows.extend(metrics([r],selected,False))
        print("New",name,flush=True)
    return {n:agg([r for r in rows if r["domain"]==n]) for n in sorted({r["domain"] for r in rows})},rows,speech
def run(report):
    report.mkdir(parents=True,exist_ok=True);lock=report/"frozen_protocol.json"
    if lock.exists() and json.loads(lock.read_text())!=POLICY:raise ValueError("Protocol changed")
    lock.write_text(json.dumps(POLICY,indent=2)+"\n")
    groups,tasks,rest=legacy();p=participants(groups["proteus"]);dor=participants(groups["dortmund"]);pan=participants(groups["pan"])
    heads,info=fit(tasks,rest,p[:6],pan[:8],dor[:10])
    print("fit",info,flush=True)
    source=f.Shared(v39.sources());profiles={}
    val=[r for r in tasks if r["domain"].startswith("proteus") and r["person"] in p[6:8]]+[r for r in rest if r["domain"]=="dortmund" and r["person"] in dor[10:]]
    check=[r for r in tasks if (r["domain"].startswith("proteus") and r["person"] in p[8:]) or (r["domain"]=="pan" and r["person"] in pan[8:])]+[r for r in rest if r["domain"]=="dortmund_holdout"]
    val=[prior(source,score(heads,r),groups,profiles) for r in val]
    cal=calibrate(val);fl=report/"frozen_thresholds.json"
    if fl.exists() and json.loads(fl.read_text())!=cal:raise ValueError("Previously frozen threshold changed")
    fl.write_text(json.dumps(cal,indent=2)+"\n");print("cal",cal,flush=True)
    check=[prior(source,score(heads,r),groups,profiles) for r in check]
    hist=metrics(check,cal["selected"]);histagg={n:agg([r for r in hist if r["domain"]==n]) for n in sorted({r["domain"] for r in hist})}
    new,rows,speech=new_audit(heads,cal["selected"])
    out=dict(policy=POLICY,fit=info,calibration=cal,historical=histagg,independent=new,speech=dict(people=len(speech),trials=sum(r["trials"] for r in speech),valid=sum(r["valid"] for r in speech),
             false_short=sum(r["false_short"] for r in speech),above_fusion_short=sum(r["above_fusion_short"] for r in speech)),historical_records=hist,independent_records=rows,speech_records=speech,release=False)
    (report/"metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");print("DONE",flush=True)
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=Path("reports/v4.2.0"));a=p.parse_args();run(a.report)
if __name__=="__main__":main()
