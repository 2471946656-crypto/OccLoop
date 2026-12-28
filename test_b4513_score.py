"""Exact toy statistics, negative cases, and equal-budget output guards."""
from itertools import product
import math
import unittest
import numpy as np
from b4513_score import binomial_upper,signed_p,paired,store_decisions,evaluate
from b4513_data import block
from b4513_motion import FEATURES,SCREENS
from test_b4513 import fixture


class Stats(unittest.TestCase):
    def test_sign_flip_includes_discordance_magnitude(self):
        for values in ([0]*3,[1,-1,1],[0,1,-1,3,2,4],[-3,1,-1,2,2],[-1]*6):
            exact = [sum(d*s for d,s in zip(values,signs))
                     for signs in product((-1,1),repeat=len(values))]
            self.assertEqual(signed_p(values),float(np.mean(np.abs(exact)>=abs(sum(values)))))

    def test_upper_group_risk(self):
        self.assertAlmostEqual((1-binomial_upper(0,648))**648,.0125,places=12)
        u = binomial_upper(6,648)
        tail = sum(math.comb(648,i)*u**i*(1-u)**(648-i) for i in range(7))
        self.assertAlmostEqual(tail,.0125,places=12)
        self.assertEqual(binomial_upper(3,3),1.)

    def test_zero_and_perfect_difference(self):
        y = np.zeros((2,20,4),bool)
        a = paired(y,y,82)
        self.assertEqual(a['p'],1.)
        self.assertEqual(a['ci_points'],[0.,0.])
        b = paired(~y,y,83)
        self.assertEqual(b['ci_points'],[100.,100.])
        self.assertEqual(b['helped'],160)
        self.assertEqual(b['group_helped'],40)
        self.assertAlmostEqual(b['p'],2.**-39,places=18)

    def test_fallback_and_empty_set_are_distinct(self):
        a = block(fixture('B',4))
        m = dict(speed={'config':(0.,.08)},full={'config':(.5,.32)},
                 ranker={'coefficient':[1.]*len(FEATURES)})
        a['cuts'][0,:] = 8
        a['prefix'][1] = False
        a['cuts'][1,:] = 1
        d,meta = store_decisions(a,m)
        self.assertEqual(d['masks'][0,0,-1],0)
        self.assertEqual(d['masks'][0,1,-1],4)
        self.assertEqual(d['answers'][0,0,meta['methods'].index('rank_full')],
                         d['answers'][0,0,meta['methods'].index('dp_speed')])
        q = evaluate(d,meta)['release']['primary']
        self.assertEqual(q['cases'],16)
        self.assertEqual(q['screens']['full']['missing'],1)
        self.assertGreaterEqual(q['screens']['full']['eliminated'],1)
        self.assertEqual(q['screens']['clear']['eliminated'],0)

    def test_label_permutation_cannot_influence_decisions(self):
        a = block(fixture('R',4))
        m = dict(speed={'config':(0.,.08)},full={'config':(.5,.32)},
                 ranker={'coefficient':[1.]*len(FEATURES)})
        p,meta = store_decisions(a,m)
        q,_ = store_decisions(dict(a,truth=1-a['truth'],reference=~a['reference'],
                                   intended=~a['intended'],keep=~a['keep'],limits=~a['limits']),m)
        for key in ('answers','routes','masks','cuts'):
            np.testing.assert_array_equal(p[key],q[key])
        for k,tag in enumerate(meta['routed']):
            name = tag.split('_',1)[1]
            route = p['routes'][:,:,k]
            eligible = np.nonzero(route>=0)
            code = p['cuts'][eligible[0],eligible[1],route[eligible]]
            self.assertFalse((code&SCREENS[name]).any())


if __name__=='__main__':
    unittest.main()
