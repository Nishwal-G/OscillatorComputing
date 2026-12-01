import unittest,tempfile,csv
from pathlib import Path
import numpy as np
from rowerlib.eventlab.analysis import phase_knots,sample_phases,slips,metrics,TAU
from rowerlib.eventlab.embedding import diffusion_fit,diffusion_project

class EventTests(unittest.TestCase):
    def test_chatter_is_retained_on_disk_but_not_counted_as_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'events.csv'
            p.write_text('time,bead,event_type,direction,cycle_index,q\n1,0,reference_crossing,1,1,0\n1.1,0,reference_crossing,-1,1,0\n1.2,0,reference_crossing,1,2,0\n2,0,stroke_switch,1,2,-1\n3,0,reference_crossing,1,3,0\n')
            knots=phase_knots(p,1);np.testing.assert_array_equal(knots[0][0],[1,3])
            y=sample_phases(knots,np.array([0,1,2,3,4]))[:,0]
            self.assertTrue(np.isnan(y[0]) and np.isnan(y[-1]));self.assertAlmostEqual(y[2],np.pi)
            with p.open() as f:self.assertEqual(len(list(csv.DictReader(f))),5)
    def test_windings_both_directions(self):
        t=np.linspace(0,10,1001)
        self.assertEqual(len(slips(t,TAU*t/2)),4)
        self.assertEqual([d for _,d in slips(t,-TAU*t/2)],[-1]*4)
        self.assertEqual(slips(t,.1*np.sin(t)),[])
    def test_locking_and_non_slipping_unlocked(self):
        t=np.linspace(0,10,1001);clock=TAU*t
        c=dict(on_min=.95,frequency_tolerance=.01,max_slips=0,slip_hysteresis=.2)
        self.assertTrue(metrics(t,clock+.2,clock,1,c)['locked'])
        self.assertEqual(metrics(t,clock+np.sin(t),clock,1,c)['regime'],'unlocked_no_confirmed_slip')
        self.assertEqual(metrics(t,clock+TAU*t,clock,1,c)['regime'],'slipping')
        self.assertFalse(metrics(t,clock*np.nan,clock,1,c)['valid'])
    def test_nystrom_reproduces_landmark_coordinates(self):
        t=np.linspace(0,5,40);x=np.c_[np.cos(t),np.sin(t)]
        eps,q,lam,psi=diffusion_fit(x)
        np.testing.assert_allclose(diffusion_project(x,x,eps,q,psi),psi*lam,atol=1e-12)

if __name__=='__main__':unittest.main()
