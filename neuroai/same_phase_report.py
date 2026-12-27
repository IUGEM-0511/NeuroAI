"""Create an aggregate-only publication summary from private v6.9 research outputs."""
import argparse,json,collections
import numpy as np
from . import same_phase as sp, cognitive_evidence as ce
from pathlib import Path
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in ('details','per_person','sources','excluded')}
 if isinstance(x,list):return [clean(y) for y in x]
 return x
def public_summary(d):
 o=json.loads((d/"aggregate.json").read_text());f=json.loads((d/"freeze.json").read_text())
 out={'version':'6.9.0','selected_route':o['route'],'leeuwis':clean(o['leeuwis']),'source_fit_windows':f['source_fit_windows'],'phase_fit_windows':f['phase_fit_windows'],'tune_proposal':f['proposal'],'history_confirmation':clean(f['check']['metrics']['risk']),'held':{}}
 for name,m in o['held'].items():
  if 'windows' not in m:continue
  x=json.loads((d/f'{name}.json').read_text());detail=x['per_person']
  z=clean(m)
  z['exclusions_n']=len(m.get('excluded',{}))
  z['evaluated_people']=len(detail)
  z['selection_counts']={k:dict(collections.Counter(v['selection'][k]['choice'] for v in detail.values())) for k in ('motor','cognitive')}
  z['reference_audit']={}
  for mode in ('event','rolling'):
   z['reference_audit'][mode]={}
   for key in ('measured','plausible','stationary','joint'):
    a=[t for v in detail.values() for t in v['selection']['references'][mode][key]]
    n=[sum(t['n'][i] for t in a) for i in (0,1)]
    av=[sum(t['available'][i] for t in a) for i in (0,1)]
    z['reference_audit'][mode][key]=dict(n=n,available=av)
  # Descriptive held task-pair diagnostic only; never used for selection.
  with np.load(d/f"{name}-scores.npz",allow_pickle=False) as data:
   r={k:data[k] for k in ("record","trial","person","domain","session","phase","kind","y","start")}
   z["task_pair_diagnostic"]={}
   for k in ("feet","both_hands","word","subtraction","navigation"):
    q=np.isin(r["kind"],["hand",k])
    if not (r["kind"]==k).any():continue
    z["task_pair_diagnostic"][k]={}
    for arm in ("motor_selected","motor_rolling_personal"):
     z["task_pair_diagnostic"][k][arm]=clean(sp.matched_phase(ce.subset(r,q),data["motor_source"][q],data[arm][q]))
  out['held'][name]=z
 return out

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.9.0"));p.add_argument("--output",type=Path,default=Path("docs/v6.9.0-aggregate.json"));a=p.parse_args();a.output.write_text(json.dumps(public_summary(a.report),indent=2,allow_nan=False)+"\n")
