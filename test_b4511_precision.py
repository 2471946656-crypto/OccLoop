from itertools import product
from fractions import Fraction
import unittest
import numpy as np
import b4511_exact as a
from b4511_forecast import features,probability
from b4511_recheck import independent_auc
import json


def fractional_energy(q,t,bits):
    step = [Fraction(int(s),15) for s in np.diff(t)]
    v = []
    for i,dt in enumerate(step):
        left = q[i,::-1] if bits[i] else q[i]
        right = q[i+1,::-1] if bits[i+1] else q[i+1]
        v.append([Fraction(int(z),1000)/dt for z in (right-left).flat])
    kinetic = sum(sum(z*z for z in w)*dt for w,dt in zip(v,step))
    acc = sum(sum((y-x)**2 for x,y in zip(v[i-1],v[i]))/(step[i]+step[i-1])
              for i in range(1,len(v)))
    return kinetic,kinetic+Fraction(2,25)*acc


class Precision(unittest.TestCase):
    def test_integer_path_costs(self):
        data = np.random.default_rng(89001).integers(0,1001,(6,5,2,2))
        for j in (0,1,2,3):
            idx = np.arange(5) if j==0 else np.delete(np.arange(5),j)
            actual = a.costs(data,idx)
            for row,x in enumerate(data):
                paths = [(0,)+bits for bits in product((0,1),repeat=len(idx)-1)]
                values = [fractional_energy(x[idx],a.T[idx],bits) for bits in paths]
                for end in [0,1]:
                    for rule in [0,1]:
                        expected = min(c[rule] for c,p in zip(values,paths) if p[-1]==end)
                        self.assertEqual(expected*a.MULT*1000**2,actual[row,rule,end])

    def test_rounded_coordinates_and_scores(self):
        q=np.random.default_rng(71918).integers(0,1001,(120,5,2,2))
        x=q/1000.
        np.testing.assert_array_equal(a.integer_units(x),q)
        with self.assertRaises(ValueError):
            a.integer_units(x+.00025)
        m=json.loads((a.ROOT/'model.json').read_text())
        mat,_=features(x)
        u=a.prefix_tracks(q)
        np.testing.assert_allclose(a.fitted_scores(u,m),probability(mat,m),atol=1.e-14)
        y=np.arange(len(x))%3==0
        self.assertEqual(independent_auc(y,a.geometric_ranks(u)),independent_auc(y,mat[:,3]))

    def test_exact_tie_policy(self):
        q=np.full((9,5,2,2),500,np.int64)
        out,ties=a.exact(q)
        self.assertFalse(out.any())
        self.assertTrue(ties.all())
