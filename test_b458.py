import unittest
import numpy as np

from b456_clearance import coefficient,schedule,decode
from b458_bound import constants,limit,cost_gap
from b458_verify import twin,budgets
from b458_spectral import full_blocks


class Tests(unittest.TestCase):
    def test_limit(self):
        for n in [2,3,4,5,10,40,1000]:
            d = 1.1
            h,c,v = constants(n,d,0.)
            self.assertAlmostEqual(c,coefficient(n))
            self.assertAlmostEqual(h,d/(4*np.cos(np.pi/(2*n))))
            sizes = [limit(n,d,e) for e in np.linspace(0,h,101)]
            self.assertTrue((np.diff(sizes)<0).all())
            self.assertAlmostEqual(sizes[-1],0.)
            self.assertEqual(limit(n,d,h),0.)
            self.assertEqual(limit(n,d,d),0.)
            self.assertGreater(limit(n,d,np.nextafter(h,0.)),0.)
            for e in [0.,.1*h,.9*h]:
                self.assertAlmostEqual(limit(n,d,e)*7,limit(n,d*7,e*7))
                self.assertAlmostEqual(cost_gap(n,d,e,limit(n,d,e)),0.)
                self.assertEqual(schedule([0,1],n,limit(n,d,e),d,e,rule='bounded')['status'],
                                 'insufficient_grid')

    def test_poles(self):
        for n in [2,3,5,24]:
            crit = constants(n,1.,0.)[0]
            for e in [0.,crit*.97,crit,2*crit]:
                p,a = twin(n,e,1)
                m,b = twin(n,e,-1)
                np.testing.assert_allclose(a[0],b[0],atol=1.e-12)
                np.testing.assert_allclose(a[-1],np.roll(b[-1],-1,axis=0),atol=1.e-12)
                if e>=crit:
                    np.testing.assert_allclose(p[0],p[-1],atol=1.e-12)
                    self.assertEqual(decode(a,[0,1],0,1,e,rule='bounded')['status'],'insufficient_schedule')
                else:
                    _,obs = twin(n,e,-1,.999999)
                    value = decode(obs,[0,1],.999999*limit(n,1.,e),1.,e,rule='bounded')
                    self.assertEqual(value['exit_to_entry'],list(range(n)))

    def test_fresh_chains(self):
        rng = np.random.default_rng(45802)
        for n in [2,3,5,9]:
            critical = constants(n,1.,0.)[0]
            for noise in [0.,.2*critical,.8*critical]:
                step = .995*limit(n,1.,noise)
                for h,b in [(0,1),(1,1),(0,2)]:
                    r = 1+h+2*b
                    t = np.arange(2*r+1)/r
                    angle = 2*np.pi*np.arange(n)/n+step*t[:,None]*2*np.sin(np.pi/n)
                    real = np.stack([np.cos(angle),np.sin(angle)],axis=2)/(2*np.sin(np.pi/n))
                    jitter = rng.normal(size=real.shape)
                    obs = real+noise*jitter/np.linalg.norm(jitter,axis=2,keepdims=True)
                    order = rng.random(real.shape[:2]).argsort(1)
                    x = np.take_along_axis(obs,order[:,:,None],axis=1)
                    missing = list(range(1,1+h))
                    x[missing] = np.nan
                    x[h+1:h+b+1] += 8.
                    got = decode(x,t,step,1.,noise,b,h,missing,rule='bounded')
                    self.assertEqual(got['exit_to_entry'],order[0].argsort()[order[-1]].tolist())

    def test_schedule_monotonicity(self):
        data = budgets()
        self.assertEqual((data[19]['sharp'],data[19]['bounded']),(5,3))
        self.assertEqual((data[17]['sharp'],data[17]['bounded']),(3,3))
        for k in ['half','endpoint','sharp','bounded']:
            self.assertTrue((np.diff([v[k] for v in data])>=0).all())

    def test_full_form(self):
        self.assertGreater(full_blocks(8)['minimum_normalized_eigenvalue'],-1.e-12)

    def test_invalid_bounds(self):
        for a in [(1,1.,0.),(2,-.1,0.),(3,1.,-.1),(3,1.,np.inf)]:
            with self.assertRaises(ValueError):
                limit(*a)
        with self.assertRaises(ValueError):
            cost_gap(2,1.,1.,0.)


if __name__=='__main__':
    unittest.main()
