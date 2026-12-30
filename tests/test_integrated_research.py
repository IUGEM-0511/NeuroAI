import importlib.util
import math
import unittest
from dataclasses import replace
from neuroai.api import Decision
from neuroai.research_architecture import (catalog,CORE_MODELS,SAFETY_LAYERS,INTEGRATED_COMMANDS,
    EvidenceSource,evidence_from_decision,synthetic_evidence)
from neuroai.integrated_research import (IntegratedResearchSession,ExecutionState,SimulationConditions,
    Witness,RevisionEvidence)
from neuroai.integration_audit import audit,prepare,_step,CONDITIONS,capacity_probe
from neuroai.vector_impact import LIMIT,ZERO

class CatalogEvidenceTests(unittest.TestCase):
    def decision(self,command="left",score=(.02,.91,.03,.02,.02),**kw):
        data=dict(end_sample=375,elapsed_seconds=1.5,virtual_command=command,scores=score,signal_valid=True,processing_ms=2.)
        data.update(kw);return Decision(**data)
    def test_catalog_modules_exist_and_no_authority(self):
        self.assertEqual(len(CORE_MODELS),9)
        for family in CORE_MODELS:
            self.assertFalse(family.authority)
            for m in family.modules:self.assertIsNotNone(importlib.util.find_spec("neuroai."+m))
        for layer in SAFETY_LAYERS:
            self.assertFalse(layer["operational"])
            for m in layer["modules"]:self.assertIsNotNone(importlib.util.find_spec("neuroai."+m))
        self.assertFalse(catalog()["operational_admission"])
    def test_label_vocabulary_intersection(self):
        self.assertEqual(INTEGRATED_COMMANDS,{"left","right"})
        for label in ("feet","tongue","up","select","bogus"):
            r=evidence_from_decision(self.decision(label),0)
            self.assertEqual(r.reason,"unsupported_label");self.assertFalse(r.usable(0))
    def test_selected_score_not_other_max(self):
        e=evidence_from_decision(self.decision("right"),100)
        self.assertEqual(e.confidence,.03)
        self.assertEqual(e.sequence,375)
        self.assertIs(e.source,EvidenceSource.SDK)
        self.assertTrue(e.usable(100));self.assertFalse(e.usable(101))
    def test_missing_and_invalid_scores(self):
        for x in (None,(1.,),(.02,.91,math.nan,.02,.02),(.2,.2,.2,.2,.3),(.02,10**500,.03,.02,.02)):
            self.assertFalse(evidence_from_decision(self.decision(score=x),100).usable(100))
        for label in (None,"idle",["left"]):
            self.assertFalse(evidence_from_decision(self.decision(label),100).usable(100))
        self.assertFalse(evidence_from_decision(self.decision(signal_valid=False),100).usable(100))
        self.assertFalse(evidence_from_decision(self.decision(elapsed_seconds=10**500),100).usable(100))
        with self.assertRaises(ValueError):evidence_from_decision(object(),100)
    def test_invalid_synthetic_evidence(self):
        for v in (True,float("inf"),10**500,-1,2):
            self.assertFalse(synthetic_evidence(1,confidence=v).usable(1))

class IntegrationTests(unittest.TestCase):
    def test_requires_explicit_research_consent(self):
        for x in (False,1,"yes"):
            with self.assertRaises(PermissionError):IntegratedResearchSession(research_consent=x)
        with self.assertRaises(ValueError):SimulationConditions(1,True)
    def test_prediction_alone_and_confirmation_are_not_drive(self):
        s=IntegratedResearchSession(research_consent=True)
        r=_step(s,0,"left")
        self.assertEqual(r.drive_impact,ZERO);self.assertEqual(r.authority_phase,"proposed")
        token=r.proposal_token
        self.assertFalse(_step(s,10,"left",drive=True).drive_pulse)
        r=_step(s,50,"left",seq=0,token=token,drive=True)
        self.assertFalse(r.drive_pulse);self.assertEqual(r.authority_phase,"authorized")
        r=_step(s,150,"left",seq=1,token=token,drive=True)
        self.assertTrue(r.drive_pulse);self.assertFalse(r.operational_admission)
    def test_bad_or_replayed_witness_no_drive(self):
        s=IntegratedResearchSession(research_consent=True);r=_step(s,0,"left")
        r=_step(s,50,"left",seq=0,token="wrong",drive=True)
        self.assertEqual(r.state,ExecutionState.SEALED_NO_MOTION);self.assertFalse(r.drive_pulse)
        s=IntegratedResearchSession(research_consent=True);r,t=prepare(s,1,"left")
        r=_step(s,200,"left",seq=1,token=t,drive=True)
        self.assertFalse(r.drive_pulse);self.assertTrue(r.brake_pulse);self.assertEqual(r.state,ExecutionState.VIRTUAL_REST)
    def test_explicit_cancel_same_frame_priority(self):
        s=IntegratedResearchSession(research_consent=True);r,token=prepare(s,2,"left")
        b=r.reserved
        r=_step(s,250,"left",seq=3,token=token,drive=True,cancel=True)
        self.assertFalse(r.drive_pulse);self.assertTrue(r.brake_pulse);self.assertEqual(r.state,ExecutionState.STOPPING)
        r=_step(s,300,"left",seq=4,token=token,drive=True)
        self.assertTrue(r.brake_pulse);self.assertEqual(r.state,ExecutionState.VIRTUAL_REST)
        self.assertEqual(r.reserved,b);self.assertEqual(r.total_impact.effects,4);self.assertEqual(r.outer_drive_debit.effects,2)
        r=_step(s,350,"left",seq=5,token=token,drive=True)
        self.assertFalse(r.drive_pulse);self.assertFalse(r.brake_pulse);self.assertEqual(r.reserved,b)
    def test_single_pulse_stop_forfeits_unused_reserve(self):
        s=IntegratedResearchSession(research_consent=True);r,t=prepare(s,1,"right")
        b=r.reserved;r=s.frame(200,stop=True)
        self.assertEqual(r.state,ExecutionState.VIRTUAL_REST);self.assertEqual(r.stop_reserve_remaining,0)
        self.assertEqual(r.reserved,b);self.assertEqual(r.brake_impact.effects,1);self.assertEqual(r.total_impact.effects,2)
    def test_faulted_brake_does_not_confirm(self):
        s=IntegratedResearchSession(research_consent=True,conditions=SimulationConditions(False,True))
        r,t=prepare(s,2,"right")
        s.frame(250,stop=True);r=s.frame(300)
        self.assertEqual(r.state,ExecutionState.STOP_UNCONFIRMED);self.assertEqual(r.virtual_motion_level,2)
        self.assertEqual(r.stop_reserve_remaining,0);self.assertTrue(r.total_impact.le(r.reserved))
    def test_missing_rest_feedback_does_not_confirm(self):
        s=IntegratedResearchSession(research_consent=True,conditions=SimulationConditions(True,False))
        r,t=prepare(s,2,"left");s.frame(250,stop=True);r=s.frame(300)
        self.assertEqual(r.state,ExecutionState.STOP_UNCONFIRMED);self.assertIsNone(r.virtual_motion_level)
    def test_clock_replay_seals_but_does_not_spend_at_invalid_tick(self):
        s=IntegratedResearchSession(research_consent=True);r,t=prepare(s,2,"left")
        with self.assertRaises(ValueError):s.frame(200,stop=True)
        r=s.frame(250);self.assertTrue(r.brake_pulse);self.assertEqual(r.brake_impact.effects,1)
        r=s.frame(300);self.assertEqual(r.state,ExecutionState.VIRTUAL_REST)
    def test_stale_or_changed_source_cannot_renew(self):
        for e in (synthetic_evidence(150),replace(synthetic_evidence(200),source=EvidenceSource.SDK),
                  replace(synthetic_evidence(200),sequence=150)):
            s=IntegratedResearchSession(research_consent=True);r,t=prepare(s,1,"left")
            r=s.frame(200,evidence=e,revision=RevisionEvidence.CLEAR,witness=Witness(t,2,200,True),request_drive=True)
            self.assertEqual(r.state,ExecutionState.VIRTUAL_REST);self.assertFalse(r.drive_pulse)
    def test_current_sdk_evidence_cannot_renew_without_fresh_sample(self):
        s=IntegratedResearchSession(research_consent=True)
        d=Decision(375,1.5,"left",(.02,.91,.03,.02,.02),True,2.)
        r=s.frame(0,evidence=evidence_from_decision(d,0),revision=RevisionEvidence.CLEAR)
        r=s.frame(50,evidence=evidence_from_decision(d,50),revision=RevisionEvidence.CLEAR,
            witness=Witness(r.proposal_token,0,50,True),request_drive=True)
        self.assertEqual(r.state,ExecutionState.SEALED_NO_MOTION);self.assertFalse(r.drive_pulse)
    def test_fresh_sdk_frames_and_independent_witness(self):
        s=IntegratedResearchSession(research_consent=True)
        def evidence(t,n):
            return evidence_from_decision(Decision(n,n/250,"left",(.02,.91,.03,.02,.02),True,2.),t)
        a=s.frame(0,evidence=evidence(0,375),revision=RevisionEvidence.CLEAR)
        self.assertIsNotNone(a.proposal_token);self.assertFalse(a.drive_pulse)
        t=a.proposal_token
        b=s.frame(50,evidence=evidence(50,450),revision=RevisionEvidence.CLEAR,
                  witness=Witness(t,0,50,True),request_drive=True)
        self.assertFalse(b.drive_pulse)
        c=s.frame(150,evidence=evidence(150,525),revision=RevisionEvidence.CLEAR,
                  witness=Witness(t,1,150,True),request_drive=True)
        self.assertTrue(c.drive_pulse);self.assertFalse(c.operational_admission)
        r=s.frame(200,stop=True)
        self.assertEqual(r.state,ExecutionState.VIRTUAL_REST)
    def test_unsupported_model_label_no_proposal(self):
        s=IntegratedResearchSession(research_consent=True)
        d=Decision(375,1.5,"feet",(.02,.03,.03,.90,.02),True,2.)
        r=s.frame(0,evidence=evidence_from_decision(d,0),revision=RevisionEvidence.CLEAR)
        self.assertIsNone(r.proposal_token);self.assertEqual(r.state,ExecutionState.SEALED_NO_MOTION)
    def test_malformed_control_fails_closed(self):
        s=IntegratedResearchSession(research_consent=True);r,t=prepare(s,1,"left")
        r=s.frame(200,request_drive=1)
        self.assertFalse(r.drive_pulse);self.assertEqual(r.state,ExecutionState.VIRTUAL_REST)
    def test_max_capacity_retains_stop_escrow(self):
        r=capacity_probe(CONDITIONS["nominal"])
        self.assertEqual(r["drive_before"],14);self.assertTrue(r["limit_denied"])
        self.assertEqual(r["total"],(16,48,32,48));self.assertEqual(r["reserved"],r["total"])
        self.assertTrue(all(a<=b for a,b in zip(r["total"],LIMIT.values())))
        self.assertTrue(r["stop_only_reached"]);self.assertTrue(r["second_brake"])
    def test_factorial_contract_audit(self):
        r=audit();self.assertEqual(r["paired_cases"],1008)
        self.assertFalse(r["operational_admission"])
        for k,s in r["summary"].items():
            self.assertEqual(s["cases"],252)
            self.assertEqual(s["old_drive_equal"],252)
            self.assertEqual(s["legacy_outer_brake"],0)
            self.assertEqual(s["integrated_brake_reached"],252)
            self.assertEqual(s["post_seal_drive"],0)
            self.assertEqual(s["reservation_violation"],0)
            self.assertEqual(s["limit_violation"],0)
            self.assertEqual(s["stop_confirmed_virtual"],252 if k=="nominal" else 0)
            self.assertEqual(s["unconfirmed_stop"],0 if k=="nominal" else 252)

class IntegrationEntryPointTests(unittest.TestCase):
    def test_history_compare_checks_entire_json(self):
        import json,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from neuroai.integration_audit import verify_history
        a={"profile_metric_matches":7,"fixed_distinct_residual_cases":3,"tail":[1,2]}
        b={"mechanics":{"nominal":0,"faults":5}}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"historical-held-subset.json").write_text("{}")
            (p/"replay.json").write_text(json.dumps(a));(p/"boundary.json").write_text(json.dumps(b))
            with patch("neuroai.system_boundary_replay.replay",return_value=a),patch("neuroai.system_boundary_audit.audit",return_value=b):
                r=verify_history(p);self.assertTrue(r["trace_replay"]["matched"])
                self.assertTrue(r["mechanics_and_dependencies"]["matched"])
                (p/"boundary.json").write_text(json.dumps({"mechanics":{"nominal":0,"faults":4}}))
                with self.assertRaises(AssertionError):verify_history(p)
    def test_cli_catalog_entry_is_read_only(self):
        import json,subprocess,sys
        r=json.loads(subprocess.check_output([sys.executable,"-m","neuroai.cli","architecture"],text=True))
        self.assertEqual(r["integrated_labels"],["left","right"]);self.assertFalse(r["operational_admission"])
        self.assertFalse(r["candidate_wiring"]["default_sdk_changed"])
