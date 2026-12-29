import unittest
from dataclasses import replace
from neuroai.active_health import ActiveLocalAuthorization,CommitSample,diagnostic_reply,ProbeReply
from neuroai.async_authorization import LocalStop,answer,revoke
from neuroai.local_reauthorization import RearmWitness
from neuroai.active_health_stress import replay_active, POLICIES
from neuroai.local_recovery_stress import replay,ISOLATED

P,H,D0,D1=(b'p'*32,b'h'*32,b'a'*32,b'b'*32)
S="independent-test-session-93"

class ActiveTests(unittest.TestCase):
    def setUp(self):
        self.local=LocalStop()
        self.local.observe(500,1,True)
        self.m=ActiveLocalAuthorization(P,H,S,self.local,RearmWitness(),
            diagnostic_keys=(D0,D1),scope="all",final_read=True,isolate_common=True)
        self.m.begin(100,"left")
        self.c,self.h=self.m.issue(100,1)
        self.probes=tuple(self.m.probes.values())
        self.replies=[diagnostic_reply(p,(D0,D1)[p.sensor],p.pattern) for p in self.probes]
        self.read_count=0
    def prove(self,r=None,t=110):
        self.m.observe_diagnostics(t,self.replies if r is None else r)
    def remote(self,t=115):
        self.m.receive(t,[answer(self.c,P,explicit_hold=True)],[answer(self.h,H)])
    def reader(self,session,epoch,command,frame,nonce,now):
        self.read_count+=1
        return tuple(CommitSample(session,epoch,command,frame,nonce,i,now,self.read_count,True,True) for i in range(2))
    def emit(self,reader=None,clock=None,**kw):
        opt=dict(predicted="left",quality_ok=True,revision_clear=True);opt.update(kw)
        return self.m.virtual_frame(140,1,505,reader=self.reader if reader is None else reader,
            receiver_clock=(lambda:140) if clock is None else clock,**opt)
    def ready(self):
        self.prove();self.remote()
    def test_happy_path_single_use(self):
        self.ready();self.assertTrue(self.emit());self.assertFalse(self.emit());self.assertEqual(self.read_count,1)
    def test_health_not_consent(self):
        self.prove();self.assertFalse(self.emit());self.assertEqual(self.read_count,0)
    def test_remote_without_diagnostics(self):
        self.remote();self.assertFalse(self.emit());self.assertTrue(self.m.terminal)
    def test_missing_one_sensor(self):
        self.prove([self.replies[0]]);self.remote();self.assertFalse(self.emit())
    def test_duplicate_one_sensor_not_two(self):
        self.prove([self.replies[0]]*2);self.remote();self.assertFalse(self.emit())
    def test_pattern_contains_both_levels(self):
        self.assertTrue(all(set(p.pattern)=={0,1} for p in self.probes))
        self.assertNotEqual(self.probes[0].nonce,self.probes[1].nonce)
    def test_stuck_high(self):
        p=self.probes[0];r=diagnostic_reply(p,D0,(1,)*len(p.pattern));self.prove([r]);self.assertTrue(self.m.terminal)
    def test_stuck_low(self):
        p=self.probes[1];r=diagnostic_reply(p,D1,(0,)*len(p.pattern));self.prove([r]);self.assertTrue(self.m.terminal)
    def test_wrong_key(self):
        with self.assertRaises(ValueError):diagnostic_reply(self.probes[0],D1,self.probes[0].pattern)
    def test_corrupt_mac(self):
        self.prove([replace(self.replies[0],tag='0'*64)]);self.assertTrue(self.m.terminal)
    def test_bad_payload(self):
        self.prove([None]);self.assertTrue(self.m.terminal)
    def test_malformed_observed_value_latches(self):
        self.prove([replace(self.replies[0],observed=object())]);self.assertTrue(self.m.terminal)
    def test_malformed_probe_fields_latch(self):
        self.prove([replace(self.replies[0],probe=replace(self.probes[0],nonce=object()))]);self.assertTrue(self.m.terminal)
    def test_invalid_diagnostic_collection_latches(self):
        self.m.observe_diagnostics(110,None);self.assertTrue(self.m.terminal)
    def test_diagnostic_timeout_before_network_expiration(self):
        self.assertFalse(self.m.tick(150));self.assertTrue(self.m.terminal)
    def test_diagnostic_cannot_recover(self):
        self.prove([self.replies[0]])
        self.m.tick(141)
        with self.assertRaises(ValueError):self.m.recover(142,"left",505,rearm_now=1005)
    def test_revocation_wins_same_tick(self):
        self.prove();self.m.receive(115,[answer(self.c,P,explicit_hold=True)],[answer(self.h,H)],[revoke(P,S,1,"left")])
        self.assertFalse(self.emit());self.assertEqual(self.read_count,0)
    def test_local_release_wins(self):
        self.ready();self.local.observe(504,2,False);self.assertFalse(self.emit());self.assertEqual(self.read_count,0)
    def test_uncertainty_wins(self):
        self.ready();self.assertFalse(self.emit(revision_clear=None));self.assertTrue(self.m.terminal)
    def test_false_prediction_consumes_frame(self):
        self.ready();self.assertFalse(self.emit(predicted="right"));self.assertFalse(self.emit())
    def test_quality_failure_consumes_frame(self):
        self.ready();self.assertFalse(self.emit(quality_ok=False));self.assertFalse(self.emit())
    def test_final_read_release_sensor0(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (replace(x[0],held=False),x[1])
        self.assertFalse(self.emit(reader=r));self.assertTrue(self.m.terminal)
    def test_final_read_release_sensor1(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (x[0],replace(x[1],held=False))
        self.assertFalse(self.emit(reader=r));self.assertTrue(self.m.terminal)
    def test_unknown_final_read(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (replace(x[0],held=None),x[1])
        self.assertFalse(self.emit(reader=r));self.assertTrue(self.m.terminal)
    def test_integrity_false(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (x[0],replace(x[1],integrity_ok=False))
        self.assertFalse(self.emit(reader=r))
    def test_stale_frame(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (replace(x[0],frame=0),x[1])
        self.assertFalse(self.emit(reader=r))
    def test_stale_nonce(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (replace(x[0],nonce="old"),x[1])
        self.assertFalse(self.emit(reader=r))
    def test_stale_epoch(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (replace(x[0],epoch=0),x[1])
        self.assertFalse(self.emit(reader=r))
    def test_old_sample_timestamp(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (replace(x[0],now=139),x[1])
        self.assertFalse(self.emit(reader=r))
    def test_same_sensor_twice(self):
        self.ready()
        def r(*a):x=self.reader(*a);return (x[0],x[0])
        self.assertFalse(self.emit(reader=r))
    def test_missing_reader(self):
        self.ready();self.assertFalse(self.emit(reader=False))
    def test_reader_exception(self):
        self.ready()
        def r(*a):raise RuntimeError("sensor fault")
        self.assertFalse(self.emit(reader=r))
    def test_clock_changes_during_read(self):
        self.ready();times=iter((140,141));self.assertFalse(self.emit(clock=lambda:next(times)));self.assertTrue(self.m.terminal)
    def test_clock_stale_at_entry(self):
        self.ready();self.assertFalse(self.emit(clock=lambda:139));self.assertEqual(self.read_count,0)
    def test_missing_clock(self):
        self.ready();self.assertFalse(self.emit(clock=False))
    def test_previous_frame_proof_cannot_grant_next(self):
        self.ready();self.assertTrue(self.emit())
        self.local.observe(509,2,True)
        c,h=self.m.issue(150,2);self.m.observe_diagnostics(160,self.replies)
        self.m.receive(165,[answer(c,P,explicit_hold=True)],[answer(h,H)])
        self.assertFalse(self.m.virtual_frame(190,2,510,predicted="left",quality_ok=True,revision_clear=True,
                    reader=self.reader,receiver_clock=lambda:190))
    def test_duplicate_old_sample_sequences(self):
        self.ready();self.assertTrue(self.emit())
        self.local.observe(510,2,True)
        c,h=self.m.issue(150,2)
        self.m.observe_diagnostics(160,[diagnostic_reply(p,(D0,D1)[p.sensor],p.pattern) for p in self.m.probes.values()])
        self.m.receive(165,[answer(c,P,explicit_hold=True)],[answer(h,H)])
        def reader(*a):return tuple(replace(x,sequence=1) for x in self.reader(*a))
        self.assertFalse(self.m.virtual_frame(190,2,511,predicted="left",quality_ok=True,revision_clear=True,
                    reader=reader,receiver_clock=lambda:190))
    def test_keys_must_be_distinct(self):
        with self.assertRaises(ValueError):ActiveLocalAuthorization(P,H,S,self.local,RearmWitness(),diagnostic_keys=(P,D1))

class ReplayTests(unittest.TestCase):
    def test_baseline_parity(self):
        for p in ("local_no_recovery","network_no_recovery",ISOLATED):
            self.assertEqual(replay_active(123,"variable_delay",p,515),replay(123,"variable_delay",p,515))
    def test_healthy_availability(self):
        r=replay_active(123,"ideal","diagnostic_commit_all",None)
        self.assertEqual(r["good"],r["intended"])
    def test_recovery_profiles_keep_independent_local_stop(self):
        # The candidate names differ from the old 'local_' prefix; the
        # independent stop must not accidentally become constant high.
        for p in POLICIES:
            for scenario in ("both_revokes_lost","local_sample_loss","local_clock_stall"):
                baseline=replay(123,scenario,"local_no_recovery",510)
                actual=replay_active(123,scenario,p,510)
                self.assertEqual(actual["local_latch"],baseline["local_latch"])
    def test_same_observed_snapshots_when_all_inputs_lie(self):
        a=replay_active(123,"common_unobservable","diagnostic_commit_all",None,trace=True)
        b=replay_active(123,"common_unobservable","diagnostic_commit_all",510,trace=True)
        self.assertEqual(a["observed_frames"],b["observed_frames"])
        self.assertGreater(b["late"],0)
    def test_stuck_high_detectable(self):
        r=replay_active(123,"all_false_without_outage","diagnostic_commit_all",510)
        self.assertEqual(r["late"],0);self.assertGreater(r["probe_failed"],0)
    def test_unobservable_common_failure_is_not_detected(self):
        r=replay_active(123,"common_unobservable","diagnostic_commit_all",510)
        self.assertGreater(r["late"],0);self.assertEqual(r["probe_failed"],0)
    def test_confirmed_probe_cannot_fix_propagation_delay(self):
        r=replay_active(1795853342,"variable_delay","diagnostic_commit_all",699)
        self.assertGreater(r["late"],0)
        fast=replay_active(1795853342,"variable_delay","diagnostic_commit_all",699,commit_lag_override=0)
        self.assertEqual(fast["late"],0)
    def test_replayed_diagnostic_no_new_frame(self):
        r=replay_active(123,"diagnostic_replay","diagnostic_commit_all",None)
        self.assertLess(r["good"],r["intended"])
    def test_commit_cached_read_rejected(self):
        r=replay_active(123,"commit_cached_sample","diagnostic_commit_all",None)
        self.assertLess(r["good"],r["intended"])

if __name__=="__main__":unittest.main()
