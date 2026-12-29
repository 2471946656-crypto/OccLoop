"""Adversarial timing fixtures. All numbers except the angles are integer microseconds."""
from math import pi
import unittest
from b4516_schedule import recover
from b4516a_clock import Rig,robust_grid
from b4516a_check import witness_check,direct_windows,feasibility


class Trigger(unittest.TestCase):
    def test_threshold(self):
        t=[0,500000,625000,750000,1250000,1375000,1500000,2000000]
        r=Rig(t,1499,22000,100000)
        self.assertEqual(r.worst()['gap_us'],752998)
        self.assertGreater(r.margin(1.7,.12),0)
        with self.assertRaises(ValueError):
            r.witness(1.7,.12)
        r=Rig(t,1500,22000,100000)
        self.assertEqual(r.worst()['gap_us'],1253000)
        witness_check(r,1.7,.12)

    def test_six(self):
        def evaluate(e):
            return robust_grid(400,6,5000,e,22000,100000,min_us=25000)
        self.assertEqual(evaluate(8999)['gap_us'],777998)
        self.assertEqual(evaluate(8999)['grid'],(0,96,124,152,248,276,304,400))
        self.assertEqual(evaluate(9000)['gap_us'],783000)
        self.assertGreater(1.7*.783+.24,pi/2)

    def test_seven(self):
        self.assertEqual(robust_grid(400,7,5000,26499,22000,100000)['gap_us'],777998)
        self.assertEqual(robust_grid(400,7,5000,26500,22000,100000)['gap_us'],783000)

    def test_finite(self):
        self.assertEqual(robust_grid(400,6,5000,8000,22000,300000)['algorithm'],'finite')
        self.assertEqual(robust_grid(400,6,5000,8000,22000,100000,min_us=155000)['spacing'],35)

    def test_nonuniform(self):
        t=[0,7,12,18,25,30,36]
        e=[1,2,0,1,1,0,0]
        w=[0,0,1,2,15,1,7]
        r=Rig(t,e,w,3,1)
        masks,worst=direct_windows(t,e,w,3,1)
        self.assertEqual(r.worst()['gap_us'],worst)
        self.assertEqual(set(map(frozenset,r.covers())),{a for a in masks if not any(a<c for c in masks)})

    def test_independent_padding_overstates(self):
        # Both changes would need 1.18 s within a total range of 2.2 s.
        y=[0.,1.18,0.]
        z=Rig([0,1000000,2000000],100000,0,0,b=0)
        self.assertEqual(z.solve(y,1.,0.)['candidates'],())
        self.assertEqual(feasibility(z,y,1.,0.,()),set())
        self.assertEqual(recover([0,1,2],y,1,0,1.,1.,.1)['candidates'],(0,))

    def test_equality(self):
        r=Rig([0,800000],100000,0,0,b=0)
        self.assertEqual(r.margin(pi/2,0.),0.)
        witness_check(r,pi/2,0.)

    def test_stationary(self):
        t=Rig([0,7,9,17],0,1,3,b=1)
        self.assertEqual(t.solve([0.,1.,-1.,pi],0.,0.)['candidates'],(1,))
        self.assertEqual(t.solve([0.,1.,-1.,pi/2],0.,0.)['candidates'],())

    def test_full_occlusion(self):
        r=Rig([0,80000,100000,120000,2000000],1,2000,40000,b=2)
        self.assertEqual(r.worst()['gap_us'],2000002)
        self.assertEqual(r.covers(),((1,2,3),))
        witness_check(r,1.7,.12)

    def test_exact_boundary(self):
        t=Rig([0,8,15,30],0,[1,3,5,1],3,b=1)
        self.assertEqual(t.covers(),((1,2),))
        t=Rig([0,8,15,30],0,[1,2,5,1],3,b=1)
        self.assertEqual(t.covers(),((1,),(2,)))

    def test_validation(self):
        for args in [([0,4],2,0,1),([0,7],[1],0,1),([0,5],1,True,0),
                     ([1,2],0,0,0),([0,10],0,0,-1)]:
            with self.assertRaises(ValueError):
                Rig(*args)
        t=Rig([0,1],0,0,0)
        for y in [[1],[0,float('nan')],[0,3.2]]:
            with self.assertRaises(ValueError):
                t.solve(y,1.,.1)


if __name__=='__main__':
    unittest.main()
