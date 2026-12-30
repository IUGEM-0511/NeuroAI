import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from neuroai.persistent_execution import (State, MemoryJournal, FileJournal, PersistentQuota,
    PersistentPlant, validate, entry)
from neuroai.minimal_execution import ActionPlan, ExtraWitness
from neuroai.execution_isolation import Dispatch, ActionKind
from neuroai.staged_execution import StagePermit

def plan(frame=0,units=4,session="session"):
    return ActionPlan(Dispatch(session,frame,str(frame),frame,frame+units+2),ActionKind.INTERRUPTIBLE,units)

def finish(q,p):
    assert q.start(p)
    for _ in range(p.units):assert q.record(p.ticket)
    assert q.finish(p.ticket,True,True,p.units)

class PersistentTests(unittest.TestCase):
    def setUp(self):
        self.store=MemoryJournal("session");self.q=PersistentQuota(self.store,"session")
    def test_restart_retains_reservation(self):
        finish(self.q,plan(0,8));q=PersistentQuota(self.store,"session")
        self.assertEqual((q.state.reserved,q.state.count,q.state.last),(8,8,0));finish(q,plan(10,8))
        self.assertEqual(q.state.count,16)
    def test_padded_never_refunds(self):
        q=PersistentQuota(self.store,"session",padded=True);finish(q,plan());finish(q,plan(10))
        self.assertEqual(q.state.reserved,32);self.assertEqual(q.state.count,8)
        self.assertFalse(q.start(plan(20)))
    def test_stale_two(self):
        old=[list(z) for z in self.store.logs];finish(self.q,plan())
        self.store.logs[:2]=old[:2];q=PersistentQuota(self.store,"session")
        self.assertTrue(q.latched);self.assertFalse(q.start(plan(10)))
    def test_all_rollback_live_detected(self):
        old=[list(z) for z in self.store.logs];finish(self.q,plan())
        self.store.logs=old;self.assertFalse(self.q.start(plan(10)))
    def test_all_rollback_boot_explicit_counterexample(self):
        old=[list(z) for z in self.store.logs];finish(self.q,plan())
        self.store.logs=old;q=PersistentQuota(self.store,"session")
        self.assertFalse(q.latched);self.assertEqual(q.state.count,0)
        # Unobservable trusted-root rollback, not a guarantee.
        self.assertTrue(q.start(plan(10)))
    def test_all_missing(self):
        self.store.logs=[[],[],[]];self.assertTrue(PersistentQuota(self.store,"session").latched)
    def test_corrupt(self):
        self.store.logs[1].append({"partial":True});self.assertFalse(self.q.start(plan()))
    def test_wrong_session(self):
        self.assertTrue(PersistentQuota(self.store,"wrong").latched)
    def test_active_restart_denied(self):
        p=plan();self.assertTrue(self.q.start(p));self.assertTrue(self.q.record(p.ticket))
        q=PersistentQuota(self.store,"session");self.assertTrue(q.latched)
        self.assertFalse(q.record(p.ticket));self.assertTrue(PersistentQuota(self.store,"session").latched)
    def test_write_omission_denies_before_effect(self):
        p=plan();plant=PersistentPlant(p,self.q);self.assertTrue(plant.accept(StagePermit(p.ticket,0,0,3,3),0))
        self.store.skip={0,1};self.assertFalse(plant.effect(0));self.assertEqual(plant.total,0)
        self.assertTrue(self.q.latched)
    def test_all_write_omission(self):
        p=plan();self.assertTrue(self.q.start(p));self.store.skip={0,1,2};self.assertFalse(self.q.record(p.ticket))
        self.assertTrue(PersistentQuota(self.store,"session").latched)
    def test_finish_mismatch_seals(self):
        p=plan();self.assertTrue(self.q.start(p));self.assertFalse(self.q.finish(p.ticket,True,True,0))
        self.assertTrue(PersistentQuota(self.store,"session").latched)
    def test_replay(self):
        p=plan();finish(self.q,p);self.assertFalse(PersistentQuota(self.store,"session").start(p))
    def test_duplicate_effect_tick(self):
        p=plan();plant=PersistentPlant(p,self.q);self.assertTrue(plant.accept(StagePermit(p.ticket,0,0,3,3),0))
        self.assertTrue(plant.effect(0));self.assertFalse(plant.effect(0));self.assertEqual(self.q.state.count,1)
    def test_witness_extra_after_restart(self):
        q=PersistentQuota(self.store,"session",require_extra=True)
        finish(q,plan());finish(q,plan(10))
        q=PersistentQuota(self.store,"session",require_extra=True);p=plan(20)
        self.assertFalse(q.start(p))
    def test_receipt_positive(self):
        q=PersistentQuota(self.store,"session",require_extra=True)
        finish(q,plan());finish(q,plan(10));p=plan(20)
        self.assertTrue(q.start(p,witness=ExtraWitness(p,20,20,True,True,True)))
    def test_invalid_transition(self):
        finish(self.q,plan());s=self.q.state
        from dataclasses import replace
        z=self.store.logs[0];z.append(entry(z,replace(s,count=0)))
        with self.assertRaises(ValueError):validate(z,"session")

class FileTests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.addCleanup(self.d.cleanup)
        self.paths=[Path(self.d.name)/str(i) for i in range(3)]
        FileJournal.provision(self.paths,"session")
    def test_actual_restart_subprocess(self):
        with FileJournal(self.paths) as st:finish(PersistentQuota(st,"session"),plan())
        code="""import sys
from neuroai.persistent_execution import FileJournal,PersistentQuota
with FileJournal(sys.argv[1:]) as s:
 q=PersistentQuota(s,'session');assert not q.latched and q.state.count==4 and q.state.reserved==4
"""
        v=subprocess.run([sys.executable,"-c",code,*map(str,self.paths)],capture_output=True,text=True)
        self.assertEqual(v.returncode,0,v.stderr)
    def test_reprovision_forbidden(self):
        with self.assertRaises(FileExistsError):FileJournal.provision(self.paths,"session")
    def test_missing_no_autoprovision(self):
        self.paths[0].unlink()
        with FileJournal(self.paths) as st:self.assertTrue(PersistentQuota(st,"session").latched)
        self.assertFalse(self.paths[0].exists())
    def test_torn_append(self):
        with self.paths[1].open("ab") as f:f.write(b'{"bad":')
        with FileJournal(self.paths) as st:self.assertTrue(PersistentQuota(st,"session").latched)
    def test_rollback_two_paths(self):
        old=[p.read_bytes() for p in self.paths]
        with FileJournal(self.paths) as st:finish(PersistentQuota(st,"session"),plan())
        for p,b in zip(self.paths[:2],old[:2]):p.write_bytes(b)
        with FileJournal(self.paths) as st:self.assertTrue(PersistentQuota(st,"session").latched)
    def test_exclusive_writer(self):
        with FileJournal(self.paths):
            with self.assertRaises(BlockingIOError):FileJournal(self.paths)
    def test_actual_process_crash_after_reserve(self):
        code="""import os,sys
from neuroai.persistent_execution import FileJournal,PersistentQuota
from neuroai.minimal_execution import ActionPlan
from neuroai.execution_isolation import Dispatch,ActionKind
s=FileJournal(sys.argv[1:]);q=PersistentQuota(s,'session')
assert q.start(ActionPlan(Dispatch('session',0,'0',0,6),ActionKind.INTERRUPTIBLE,4))
os._exit(0)
"""
        v=subprocess.run([sys.executable,"-c",code,*map(str,self.paths)],capture_output=True,text=True)
        self.assertEqual(v.returncode,0,v.stderr)
        with FileJournal(self.paths) as st:
            q=PersistentQuota(st,"session");self.assertTrue(q.latched);self.assertEqual(q.state.reserved,4)
    def test_split_commit(self):
        with FileJournal(self.paths) as st:
            q=PersistentQuota(st,"session");original=st.append
            def fault(i,r):
                if i==0:raise OSError("simulated crash")
                original(i,r)
            st.append=fault
            self.assertFalse(q.start(plan()))
        with FileJournal(self.paths) as st:self.assertTrue(PersistentQuota(st,"session").latched)

if __name__=="__main__":unittest.main()
