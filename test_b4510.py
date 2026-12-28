import unittest
from itertools import combinations
import numpy as np

from b4510_clock import observe,plan,messages
from b458_bound import limit
from b4510_grid import D,V,EPS,GRID,TIMING,design,ROOT


def admissible(time,lag,delta,r):
    # Every subset after up to r-1 missing positions. Test the true times
    # at both ends of the lag range instead of creating a virtual timeline.
    for d in lag:
        t = np.array(time,float)
        t[1:-1] -= d
        if (np.diff(t)<=0).any():
            return False
        for skip in combinations(range(1,len(t)-1),min(len(t)-2,r-1)):
            if np.diff(np.delete(t,list(skip))).max()>=delta:
                return False
    return True


class Tests(unittest.TestCase):
    def test_clock_grid(self):
        with np.load(ROOT/'design.npz') as f:
            for k,v in design().items():
                np.testing.assert_array_equal(f[k],v)
            for k in ['U','F']:
                self.assertEqual(f[k+'_keep'].sum(),216)
        self.assertEqual(TIMING['low'],[0,12,13,14,20])
        self.assertEqual(TIMING['high'],[0,13,14,15,20])
        self.assertEqual(TIMING['broad'],[0,9,10,11,17,18,19,20])
        self.assertEqual(TIMING['range'],[0,12,13,14,19,20])

    def test_all_subsets(self):
        rng = np.random.default_rng(451012)
        for _ in range(20):
            grid = np.cumsum(rng.uniform(.3,1.,8))
            v = rng.uniform(.1,.8)
            lag = sorted(rng.uniform(.01,1.2,2))
            tau = limit(3,1.,.02)/v
            for h,b in [(0,0),(1,0),(0,1),(1,1)]:
                choice = plan(grid,3,v,1.,.02,b,h,lag)
                exact = None
                for m in range(7):
                    if any(admissible(grid[[0,*s,7]],lag,tau,1+h+2*b)
                           for s in combinations(range(1,7),m)):
                        exact = m
                        break
                self.assertEqual(choice['interiors'],exact)
                if exact is not None:
                    self.assertTrue(admissible(choice['times'],lag,tau,1+h+2*b))

    def test_message_threshold(self):
        def solve(lo,eta):
            return messages(GRID,3,V,D,3,[lo,.45],eta,EPS,1)
        self.assertEqual(solve(0.,0.)['messages'],5)
        self.assertEqual(solve(.30,.03)['bits'],1)
        self.assertAlmostEqual(solve(.30,.03)['cuts'][0],.35)
        threshold = limit(3,D,EPS)/V-1.15
        self.assertEqual(solve(.30,threshold-1.e-8)['messages'],2)
        self.assertIsNone(solve(.30,threshold+1.e-8)['messages'])
        # An estimate exactly at the split cannot support even one triple
        # at the mathematical critical error (strict bound).
        tau = threshold+1.15
        test = [(.35-threshold),(.35+threshold)]
        for choices in combinations(GRID[1:-1],3):
            first,last = choices[0],choices[2]
            self.assertGreaterEqual(max(last-test[0],2-first+test[1])+1.e-13,tau)

    def test_messages_on_a_dense_grid(self):
        for h in [0.,.015,.03]:
            z = messages(GRID,3,V,D,3,(0.,.45),h,EPS,1)
            for est in np.linspace(-h,.45+h,101):
                choose = int(np.searchsorted(z['cuts'],est))
                lag = [max(0.,est-h),min(.45,est+h)]
                self.assertTrue(admissible(GRID[z['schedules'][choose]],lag,limit(3,D,EPS)/V,3))

    def test_decode(self):
        t = GRID[TIMING['broad']]
        x = np.tile(np.array([[0.,0.],[.38,0.],[0.,.38]])[None],(len(t),1,1))
        x[2] += 2.
        self.assertEqual(observe(x,t,V,D,EPS,1,lag=(0.,.45))['exit_to_entry'],[0,1,2])
        self.assertEqual(observe(x[:2],t[[0,-1]],0.,D,EPS,1,lag=(0.,2.))['exit_to_entry'],[0,1,2])
        with self.assertRaises(ValueError):
            observe(x,t,V,D,EPS,1,lag=(.1,.9))
        with self.assertRaises(ValueError):
            plan(GRID,3,V,D,EPS,1,lag=(.4,.1))


if __name__=='__main__':
    unittest.main()
