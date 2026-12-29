"""Minimum fault durations for a two-object exit. No image or scoring imports."""
import unittest
from math import pi
from b4516b_duration import Duration,on_records,duration2
from b4516a_clock import Rig


T=[0,480000,620000,760000,1240000,1380000,1520000,2000000]


class TestIntervalCost(unittest.TestCase):
    def test_exposure_touch(self):
        trial=Rig(T,8000,22000,0)
        self.assertEqual(duration2(trial,[1,2]),204000)
        self.assertEqual(duration2(trial,[]),0)
        self.assertEqual(duration2(trial,[1]),0)

    def test_critical(self):
        for drift,b in [(0,118000),(8000,102000),(9000,100000),(10000,98000)]:
            d=Duration(T,drift,22000,1.70,.12)
            self.assertEqual(d.worst()['required2'],2*b)

    def test_example(self):
        d=Duration(T,8000,22000,1.70,.12)
        q=d.infer([0.,0.,0.,1.3,0.,0.,0.,0.])['required2']
        self.assertEqual(q[0],0)
        self.assertEqual(on_records(q,100000),1)
        self.assertGreater(q[1],200000)

    def test_representatives(self):
        v=Duration(T,8000,22000,1.70,.12)
        y=[0.,-.3,-.4,.45,.1,.2,.3,.5]
        s=v.infer(y)['required2']
        y[3]-=pi
        self.assertEqual(s,v.infer(y)['required2'])
        y[-1]-=pi
        self.assertEqual(s[::-1],v.infer(y)['required2'])

    def test_half(self):
        t=Rig([0,50000,155000,300000],[1,3,5,7],[20000,20001,22000,19000],0)
        self.assertEqual(duration2(t,[1,2]),167983)
        self.assertEqual(on_records((None,167983),83991),0)
        self.assertEqual(on_records((0,167983),83992),3)

    def test_no_interior(self):
        d=Duration([0,1000000],0,0,pi/2,0.)
        self.assertEqual(d.infer([0.,pi/2])['required2'],(0,0))
        self.assertEqual(d.worst()['required2'],0)

    def test_inconsistent(self):
        d=Duration([0,80000,200000],0,0,0.,0.)
        self.assertEqual(d.infer([0.,.2,.4])['required2'],(None,None))
        self.assertIsNone(d.worst())

    def test_validation(self):
        with self.assertRaises(ValueError):
            on_records((0,-1),2)
        with self.assertRaises(ValueError):
            Duration(T,8000,22000,1.70,pi/4)
        with self.assertRaises(ValueError):
            Duration(T,8000,22000,1.70,.12).infer([0,1])
        with self.assertRaises(ValueError):
            duration2(Rig(T,0,22000,0),[0])


if __name__=='__main__':
    unittest.main()
