"""B45.15e preregistration fixtures. No evaluation images or fitted E coefficients."""
from functools import lru_cache
from itertools import product
import unittest
import numpy as np
from b4515_grid import masks, models, LAWS
from b4515_bank import capture
from b4515c_potential import build, FIELDS
from b4515d_policy import inputs, ends
from b4515e_policy import infer, rules, margins, CELLS, METHODS, BRANCH
from b4515e_bank import checked
from b4515e_fit import fit, samples, previous
from b4515e_score import observations, flattened, summarize, factorial, test as paired_test, check_safety


@lru_cache(None)
def packet(law):
    j = LAWS.index(law)
    raw = capture(9979501+j, law, -1 if j<2 else j-1, checked()['hom'])
    f = {k: v if k in ('index','pixels') else np.asarray(v)[None] for k,v in raw.items() if k in FIELDS}
    return build(f, masks(law), *models())


@lru_cache(None)
def dummy():
    r = np.random.default_rng(9979510)
    x = r.normal(size=(220, 35))
    return fit([(x, r.integers(2, size=220).astype(float), r.integers(2, size=220).astype(float),
                 np.ones(220))])


def synthetic(law):
    d = dict(packet(law))
    d.update(infer(inputs(d), dummy(), previous()))
    truth = np.zeros_like(d['mask'], dtype=int)
    truth[:, :, 1:] = 1
    bit = (masks(law)[None, :, None] >> d['address']) & 1
    pred = np.where(bit[..., None, None] == 0, d['table'], d['table'][..., ::-1])
    return d, dict(truth=truth, reply=bit, decisions=pred, keep=np.ones(1,bool),
                   bad_input=np.zeros_like(truth,bool), true_paths=np.zeros_like(d['cuts'],bool),
                   max_error=np.zeros_like(truth,float))


class PairedMaps(unittest.TestCase):
    def test_exact_joint_distribution(self):
        r = np.random.default_rng(9979512)
        maps = set(map(tuple, BRANCH))
        self.assertEqual(maps, set(product((0,1), repeat=2)))
        for a in r.dirichlet(np.ones(4), size=64):
            v = a.reshape(2,2)  # error relative to passive by status
            u = v[0].sum()-v[1].sum()
            z = v.trace()-v[0,1]-v[1,0]
            actual = []
            for arm in BRANCH:
                correct = sum(v[e,s]*p*(e==arm[s^f]) for e,s in product((0,1), repeat=2)
                              for f,p in enumerate([.95,.05]))
                actual.append(2*correct-1)
            np.testing.assert_allclose(margins(np.array([u,z])), actual, rtol=0, atol=1e-15)

    def test_ties_guard_and_unique(self):
        means = np.array([[0,0],[-.18,.2],[.1,-.9],[.1,-.9],[.1,-.9],[.1,-.9]])
        means[1,0] = -.9*.2
        score = margins(means)
        limited = np.array([0, 0, 2, 3, 3, 3])
        two = np.array([1,1,1,1,1,0], bool)
        mixed = np.array([1,1,1,1,0,1], bool)
        selected, gain = rules(score, limited, two, mixed, score)
        self.assertEqual(selected[:, 0].tolist(), [0,1,3,3,0,0])
        self.assertEqual(selected[:, 4].tolist(), [0,0,0,3,0,0])
        self.assertEqual(selected[4, 1], 3)
        self.assertFalse(selected[5].any())
        np.testing.assert_allclose(gain, [0,0,.355,.355,0,0])

    def test_grid_and_old_fixtures(self):
        g = checked()
        ids = np.concatenate([g[k+'_seed'] for k in LAWS])
        self.assertEqual(len(np.unique(ids)), 3200)
        self.assertFalse(np.isin(ids,np.arange(9979500,9979520)).any())
        for k in LAWS:
            self.assertTrue((g[k+'_keep'].reshape(-1,20).sum(1)==18).all())

    def test_no_truth_or_ids(self):
        f = inputs(packet('Q'))
        for key in ('reply','truth','seed','keep','world','law','patterns','actual','target','slot'):
            with self.assertRaises(ValueError):
                infer(dict(f, **{key:0}), dummy(), previous())

    def test_permutation_and_context(self):
        f = inputs(packet('T'))
        alt = dict(f, potential=1-f['potential'], signs=f['signs'][..., ::-1],
                   cuts=f['cuts'][..., np.arange(24)^1])
        a, b = [infer(z, dummy(), previous()) for z in (f,alt)]
        for key in a:
            np.testing.assert_array_equal(a[key], 1-b[key] if key == 'table' else b[key])
            np.testing.assert_array_equal(a[key], a[key][:, ::-1, ::-1])
        for m in (0, 1, 5, 10, 15):
            tiny = infer({k:v[:, m:m+1, :1] for k,v in f.items()}, dummy(), previous())
            for key in tiny:
                np.testing.assert_allclose(tiny[key], a[key][:, m:m+1, :1], atol=1e-14)

    def test_targets(self):
        for k in LAWS:
            d, y = synthetic(k)
            _, a, b, w = samples(d, y, masks(k))
            use = (d['mask']==3) & (observations(d,y,masks(k))['w']>0)
            old = ends(d['potential'])[0]
            self.assertEqual(len(a), int(use.sum()))
            np.testing.assert_array_equal(a, (old==y['truth'])[use])
            np.testing.assert_array_equal(b, (old==y['truth'])[use].astype(int)^y['reply'][use])
            self.assertTrue((w>0).all())

    def test_cells_and_choices(self):
        for k in LAWS:
            d, y = synthetic(k)
            t = d['table']
            passive = t[..., METHODS.index('ignore'), :]
            for label, methods in CELLS.items():
                d0,d1,a0,a1 = [t[..., METHODS.index(name), :] for name in methods]
                np.testing.assert_array_equal(d0, passive)
                np.testing.assert_array_equal(d1[...,0], passive[...,0])
                np.testing.assert_array_equal(a0[...,0], a1[...,0])
                np.testing.assert_array_equal(a0[...,0], a0[...,1])
                if label != 'all':
                    accept = d['accept'][..., 0 if label=='gate' else 4]
                    for arm in (d1,a0,a1):
                        np.testing.assert_array_equal(arm[~accept], passive[~accept])
            self.assertEqual(check_safety(d,y,y['keep'])['outside'],0)
            np.testing.assert_array_equal(t[...,0,0]!=t[...,0,1], d['gain']>0)

    def test_accounting(self):
        for k in LAWS:
            d, y = synthetic(k)
            r = observations(d,y,masks(k))
            s = summarize(**flattened(r))
            self.assertEqual(s['mass'],72)
            for name, cells in CELLS.items():
                effects = s['factors'][name]
                units = [s['methods'][m]['units20'] for m in cells]
                self.assertEqual(effects['interaction20'],units[2]-units[3]-units[0]+units[1])
                q = effects['edges']['D0_A1']
                self.assertEqual(q['units20'], units[0]-units[3])
            for name in METHODS:
                v = s['methods'][name]
                self.assertAlmostEqual(v['units20']*5/72, v['percent'][2])

    def test_synthetic_attribution(self):
        # Two clean cases. One harmful and one helpful change under relaxation.
        e = np.zeros((2,len(METHODS),2),bool)
        for k in ('ignore','direct'):
            e[0,METHODS.index(k),:]=True
        e[1,METHODS.index('anchor0'),:]=True
        e[1,METHODS.index('anchor'),0]=True
        s = factorial(e,np.array([2,3]),CELLS['all'])
        self.assertEqual(s['edges']['D0_D1']['units20'],0)
        self.assertEqual(s['edges']['D0_A0']['units20'],-20)
        self.assertEqual(s['edges']['A0_A1']['units20'],3)
        self.assertEqual(s['edges']['D0_A1']['units20'],-17)
        self.assertEqual(s['sham_minus_real20']['A1'],-27)

    def test_zero_and_strict_gain(self):
        def check(worse):
            e = np.zeros((8,1,1,len(METHODS),2),bool)
            e[...,METHODS.index('blind'),:] = worse
            case = dict(e=e, w=np.full((8,1,1),72))
            return paired_test({'Q':case, 'L':case}, 'blind', 0)
        same, better = check(False), check(True)
        self.assertFalse(same['passed'])
        self.assertEqual(same['ties'],16)
        self.assertEqual(better['wins'],16)
        self.assertTrue(better['passed'])
        self.assertEqual(better['ci_points'],[100.,100.])


if __name__ == '__main__':
    unittest.main()
