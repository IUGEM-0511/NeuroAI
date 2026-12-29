import unittest
from dataclasses import replace
from neuroai.path_coverage import ObservationPath, assess, BoundaryVeto, Ticket, VetoSample
from neuroai.path_coverage_stress import replay_coverage

def paths():
    return tuple(ObservationPath(s,(s+"-physical",s+"-read"),(s+"-physical",s+"-read")) for s in ("a","b","stop"))

class CoverageTests(unittest.TestCase):
    def test_upstream_bypass_and_shared_and_unknown(self):
        a,b,c=paths()
        self.assertTrue(assess((a,b,c)).qualified)
        self.assertFalse(assess((replace(a,exercised=(a.domains[1],)),b,c)).qualified)
        self.assertFalse(assess((a,b,replace(c,domains=c.domains+(a.domains[0],),exercised=c.exercised+(a.domains[0],)))).qualified)
        self.assertFalse(assess((a,b,replace(c,known=False))).qualified)
        self.assertFalse(assess((a,b,b)).qualified)

    def test_veto_cannot_grant_or_retry(self):
        t=Ticket("s",1,1,"n",10,12)
        g=BoundaryVeto(paths())
        self.assertFalse(g.stage(t,parent_accepted=False,test_ok=True))
        self.assertFalse(g.stage(t,parent_accepted=True,test_ok=True))
        g=BoundaryVeto(paths())
        self.assertTrue(g.stage(t,parent_accepted=True,test_ok=True))
        self.assertFalse(g.release(10,VetoSample(t,10,1,False,True),session="s",epoch=1,still_authorized=True,test_ok=True))
        self.assertTrue(g.latched)

    def test_binding_expiry_and_single_use(self):
        t=Ticket("s",1,1,"n",10,12)
        for sample,now,epoch,authorized in [
            (VetoSample(t,10,1,True,True),11,1,True),
            (VetoSample(t,10,1,True,False),10,1,True),
            (VetoSample(t,10,1,True,True),10,2,True),
            (VetoSample(t,10,1,True,True),10,1,False),
            (VetoSample(replace(t,nonce="old"),10,1,True,True),10,1,True)]:
            g=BoundaryVeto(paths());self.assertTrue(g.stage(t,parent_accepted=True,test_ok=True))
            self.assertFalse(g.release(now,sample,session="s",epoch=epoch,still_authorized=authorized,test_ok=True))
        g=BoundaryVeto(paths());self.assertTrue(g.stage(t,parent_accepted=True,test_ok=True))
        s=VetoSample(t,10,1,True,True)
        self.assertTrue(g.release(10,s,session="s",epoch=1,still_authorized=True,test_ok=True))
        self.assertFalse(g.release(10,s,session="s",epoch=1,still_authorized=True,test_ok=True))
        g=BoundaryVeto(paths());self.assertFalse(g.stage(replace(t,deadline=10),parent_accepted=True,test_ok=True))

    def test_topology_fault_and_staged_actual_timing(self):
        out=replay_coverage(123,"upstream_test_bypass","covered_all",None,trace=True)
        self.assertFalse(out["coverage_qualified"]);self.assertEqual(out["good"],0)
        self.assertGreater(out["blocked"],0)
        out=replay_coverage(123,"main_outage","covered_staged5",None,trace=True)
        self.assertTrue(any(t%50==5 for t in out["emissions"]))
        self.assertEqual(len(out["emissions"]),out["good"])
        out=replay_coverage(123,"main_outage","covered_staged5",503,trace=True)
        self.assertEqual(out["late"],sum(t>=503 for t in out["emissions"]))

if __name__=="__main__":unittest.main()
