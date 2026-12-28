import unittest
from b342 import np, ROOT, json, bounds, PERM, cue, NAMES, MODES


class Intervention(unittest.TestCase):
    def test_constraints(self):
        seeds = set()
        for j in range(6):
            with np.load(ROOT/f'speed{j}.npz') as f:
                seeds.update(f['source'])
                for params,y,k in zip(f['params'],f['label'],f['decoy']):
                    self.assertNotEqual(y,k)
                    for perm in PERM:
                        self.assertTrue(bounds(params[0],perm)[0])
                    for q,c in zip(params[1:],(y,k)):
                        np.testing.assert_array_equal(q,cue(params[0],c))
                        self.assertTrue(bounds(q,PERM[y])[0])
                x = f['centers'][:,:,[0,-1]]
                np.testing.assert_allclose(x,np.repeat(x[:,:1],3,axis=1),atol=1e-6)
        self.assertEqual(len(seeds),360)

    def test_pairing(self):
        r = np.genfromtxt(ROOT/'speed.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
        result = json.loads((ROOT/'speed.json').read_text())
        for name in NAMES:
            forced = []
            for mode in MODES:
                v = r[(r['mode']==mode)&(r['method']==name)]
                if mode==MODES[0]:
                    base = v
                for k in ('seed','truth','decoy','ticks'):
                    np.testing.assert_array_equal(v[k],base[k])
                err = v['truth']!=v['pred']
                forced.append(err.mean())
                stats = result[mode][name]
                self.assertEqual(err.sum(),stats['forced'])
                self.assertEqual((err*v['released']).sum(),stats['wrong'])
                self.assertEqual((v['pred']==v['decoy']).sum(),stats['decoy'])
            self.assertAlmostEqual(forced[2]-forced[1],result['decoy_minus_aligned'][name][0])
