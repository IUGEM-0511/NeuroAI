"""v10.6 exact historical trace replay and cross-version comparisons.

The archived v10.5 held summaries are inputs, not training data. Uses existing
candidate paths unchanged. Results are research-only.
"""
import argparse,json
from pathlib import Path
from .energy_stop_stress import PROFILES,simulate,metrics,proxy
from .worst_case_envelope_stress import proxy as material_proxy
from .independent_observability_stress import proxy as terminal_proxy
from .vector_impact_stress import parent_law,worse
from .execution_isolation_stress import parents
from .staged_execution_stress import EXTRA
from .execution_isolation import ActionKind
from .local_recovery_stress import cases

KIND=ActionKind.INTERRUPTIBLE
CONTROLS=("ideal","material_low_profile_clean","energy_independent_low","energy_brake_reserve_lost","energy_unconfirmed_rest")
KEYS=("vector_total","vector_post","vector_violations","vector_violation","step_violation",
      "post_units","post_starts","post_completions","last_post_delay","unmodified_completed","energy")

def replay(archive):
    if archive["version"]!="10.5.0" or archive["seed"]!=1052 or archive["cases_per_law_kind"]!=40:
        raise ValueError("expected v10.5 held protocol seed 1052, 40 tapes")
    kind=KIND.value;tapes=cases(40,1052)
    old={l:r[kind] for l,r in archive["laws"].items()}
    residual=[l for l,r in old.items() if r["energy_fixed"]["vector_violations"] or r["energy_fixed"]["step_violations"]]
    laws=tuple(dict.fromkeys((*residual,*CONTROLS)))
    if not set(laws)<=set(old):raise ValueError("archive lacks laws")
    reports={};witnesses=[];parity=0;overlap=0
    for law in laws:
        b=parent_law(terminal_proxy(material_proxy(proxy(law))))
        rows=[];lost=0;clean_lost=0;matched_no_risk=0;post_mask=0;fixed_cum_and_step=0
        for s,rel in tapes:
            parent=parents(s,EXTRA.get(b,b),rel)["covered_recovered"]
            row={p:simulate(s,law,rel,KIND,p,parent) for p in PROFILES}
            rows.append((rel,row))
            a=row["material_v104"];f=row["energy_fixed"];r=row["energy_rated"]
            fixed_cum_and_step+=bool(f["vector_violation"] and f["step_violation"])
            if f["vector_violation"] or f["step_violation"]:
                witnesses.append({"law":law,"seed":s,"release":rel,
                    "profiles":{p:{k:row[p][k] for k in KEYS} for p in PROFILES}})
            if rel is None and f["unmodified_completed"]<a["unmodified_completed"]:
                lost+=a["unmodified_completed"]-f["unmodified_completed"];clean_lost+=1
                matched_no_risk+=not worse(a,f)
            if f["energy"].get("unreserved_brake_attempts",0)==0 and f["post_units"]>0:post_mask+=1
        aggregates={p:metrics(rows,p) for p in PROFILES}
        # JSON roundtrip resolves tuples, but metrics are otherwise bit-exact.
        aggregates=json.loads(json.dumps(aggregates))
        for p,m in aggregates.items():
            if set(m)!=set(old[law][p]):raise AssertionError((law,p,"metric set changed"))
            for k,v in m.items():
                if v!=old[law][p][k]:raise AssertionError((law,p,k,v,old[law][p][k]))
                parity+=1
        overlap+=fixed_cum_and_step
        reports[law]={"historical_match":True,"profiles":aggregates,
            "fixed_cumulative_and_step_overlap":fixed_cum_and_step,
            "normal_tapes_losing_unmodified_completion":clean_lost,
            "normal_unmodified_completions_lost_vs_v104":lost,
            "loss_tapes_without_comparator_risk_worsening":matched_no_risk,
            "post_effect_tapes_without_unreserved_brake_attempt":post_mask}
        print(law,flush=True)
    fixed=[reports[l]["profiles"]["energy_fixed"] for l in residual]
    return {"version":"10.6.0","seed":1052,"tapes_per_law":40,"residual_laws":residual,
        "controls":CONTROLS,"scored_paired_cases":len(laws)*40,"profile_metric_matches":parity,
        "fixed_residual_cumulative":sum(r["vector_violations"] for r in fixed),
        "fixed_residual_step":sum(r["step_violations"] for r in fixed),"fixed_overlap":overlap,
        "fixed_distinct_residual_cases":len(witnesses),
        "reports":reports,"witnesses":witnesses,"operational_admission":False,
        "scope":"same historical held tapes, no new generalization or safe recovery claim"}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(replay(json.loads(a.archive.read_text())),indent=2)+"\n")
