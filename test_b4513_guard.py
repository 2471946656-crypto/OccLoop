"""Fixtures for continuous reversal fits. No study test records loaded."""
import unittest
import json
import numpy as np
from b4513_guard_bank import schedule,special,MAIN
from b4513_guard import build,decisions,metrics
from b4513_counterexample import witness
from b4513_profiles import profiles
from b4513_grid import TIMES


class Supplement(unittest.TestCase):
    def test_off_grid_equal_and_unequal_slopes(self):
        for skip in [5,6,7]:
            t = np.delete(TIMES,skip)
            for point in [-.83,0,.416,1.,1.52]:
                a = -1.31*np.abs(t-point)+2.13
                b = .6*t+1.339-1.81*np.maximum(t-point,0.)
                c = .76*t-.66
                z = profiles(np.stack([a,b,c]),t)
                self.assertLess(z[0,1],1.e-22)
                self.assertLess(z[1,2],1.e-22)
                self.assertLess(z[2,0],1.e-22)
                self.assertTrue(np.all(z[:,2]<=z[:,1]+1.e-14))

    def test_bound_by_all_grid_fits(self):
        g = np.random.default_rng(64512)
        t = np.delete(TIMES,5)
        a = g.normal(size=(40,len(t)))
        val = profiles(a,t)
        for x in np.linspace(-1,2,211):
            for col,design in [(1,[np.ones(len(t)),abs(t-x)]),
                               (2,[np.ones(len(t)),t,np.maximum(t-x,0.)])]:
                z = np.array(design).T
                v = a.T-z@np.linalg.lstsq(z,a.T,rcond=None)[0]
                self.assertTrue((val[:,col]<=np.mean(v*v,axis=0)+1.e-11).all())
        np.testing.assert_allclose(val,profiles(2.35-a,t),rtol=1.e-12,atol=1.e-12)

    def test_stress_counterexample(self):
        row = witness()
        self.assertLess(row['max_speed'],.16)
        self.assertGreater(row['spacing'],.14)
        self.assertGreater(row['peak_slew'],3.2)
        self.assertEqual(row['screens']['full'],2)
        self.assertEqual(row['screens']['clear'],3)

    def test_schedule_and_images(self):
        d = schedule()
        seeds = np.concatenate([v for k,v in d.items() if k.endswith('_seed')])
        self.assertEqual(len(np.unique(seeds)),4560)
        for k,v in d.items():
            if k.endswith('_keep') and k.startswith('test'):
                self.assertTrue((v.reshape(-1,20).sum(1)==18).all())
        for law in 'JL':
            rows = [special(11740001+j,law,d['hom']) for j in range(4)]
            data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
            data['keep'] = np.ones(len(rows),bool)
            a = build(data)
            self.assertTrue(a['limits'][:,:2].all())
            self.assertFalse(a['limits'][:,2].any())
            self.assertTrue(a['intended'].any(1).all())
            old = json.loads((MAIN/'model.json').read_text())
            m = dict(ranker={'coefficient':np.ones(22)},selection={
                'classic':{'options':(0,0,0)},'profile_dp':{'options':(10,1,100.)}})
            result = decisions(a,m,old)
            table,err = metrics(result,law)
            self.assertEqual(table['release']['seven']['clear']['false_exclusions'],0)
            self.assertEqual(err.shape,(4,7,8))
            alt = decisions(dict(a,truth=1-a['truth'],keep=~a['keep']),m,old)
            np.testing.assert_array_equal(result['answers'],alt['answers'])


if __name__=='__main__':
    unittest.main()
