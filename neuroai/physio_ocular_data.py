"""Verified real waveform processing for v5.7, with v5.6 frozen comparators."""
from pathlib import Path
import hashlib
import numpy as np
from . import ocular_correction as oc, ocular_correction_data as prior, relative_state_data as rd
from . import physio_ocular as po, ocular_correction_audit as audit

ROOT=Path("data/physio_v57")
SCHEMA="v57-adaptive-protected-raw-v1"

def refs(regime,sources,base):
    rest=[];ocular=[]
    for rows,_,signals in sources:
        for r,(x,e) in zip(rows,signals,strict=True):
            if r["state"]=="task":continue
            if regime=="a2":
                q=(r["tick"]%4==0)&(r["tick"]>=4)&(r["tick"]+4<=84)
            else:
                if r["state"]=="unknown" and r["run"] not in (2,3):continue
                start=r["tick"][0]
                q=(r["tick"]%4==0)
                if r["state"]!="unknown":q&=(r["tick"]+4<=start+80)
            st=np.rint(r["tick"][q]*250/4).astype(int)
            (ocular if r["state"]=="unknown" else rest).extend(oc.windows(e,st,250))
    return po.AdaptiveOcular(base.coef,250,regime=="a2").calibrate(np.asarray(rest),np.asarray(ocular))

def transform(regime,p,day,source,base,model,sha,prepare=True):
    rows=prior.transform(regime,p,day,source,base,sha,prepare)
    _,source_hash,signals=source
    coeff=None if model.coef is None else hashlib.sha256(model.coef.tobytes()).hexdigest()
    ident=dict(schema=SCHEMA,source=source_hash,history=sha,coef=coeff,low=model.low,high=model.high)
    def build():
        out={}
        for r,(x,e) in zip(rows,signals,strict=True):
            starts=np.rint(r["tick"]*250/4).astype(int);parts={}
            for j in range(0,len(starts),128):
                u=oc.windows(x,starts[j:j+128],250);v=oc.windows(e,starts[j:j+128],250)
                a,b,q,stats=model.apply(u,v)
                z,verified,_=base.correct(u,v)
                entry=dict(dynamic_power=oc.power(a,250,regime=="a2"),protected_power=oc.power(b,250,regime=="a2"),adaptive_valid=q,**stats)
                # Independent sample-wise absolute correlation to physical EOG
                # in the completed observation window (not neural truth).
                for key,w in (("raw_coupling",u),("fixed_coupling",z),("dynamic_coupling",a),("protected_coupling",b)):
                    vout=np.full(len(q),np.nan)
                    if q.any():
                        ww=po.car(w[q],regime=="a2")
                        vout[q]=audit.coupling(ww,oc.predictor(v[q],250))
                    entry[key]=vout
                for k,w in entry.items():parts.setdefault(k,[]).append(w)
            i=r["run"];out[f"{i}_tick"]=r["tick"]
            for k,v in parts.items():out[f"{i}_{k}"]=np.concatenate(v)
        return out
    z=rd.cache(ROOT,f"{regime}-{p}-{day}",ident,build,prepare)
    result=[]
    for r in rows:
        i=r["run"];assert np.array_equal(r["tick"],z[f"{i}_tick"])
        data={k.split("_",1)[1]:v for k,v in z.items() if k.startswith(f"{i}_") and k!=f"{i}_tick"}
        for prefix in ("dynamic","protected"):
            a=rd.feature_arrays(data[prefix+"_power"],r["eye"])
            data[prefix+"_abs"]=a["motor_abs"];data[prefix+"_rel"]=a["motor_rel"]
        result.append(dict(r,**data))
    return result
