import unittest
from b35 import (np, torch, ROOT, NAMES, MODES, SIZES, load, observe, single_batch,
                 previous, residual, release, json)
from b35_audit import models, flips


class Verify(unittest.TestCase):
    def test_splits_and_pairing(self):
        sources = set()
        for b,n in SIZES.items():
            for j in range(n//60):
                with np.load(ROOT/f'{b}_{j}.npz') as f:
                    for src in f['source']:
                        self.assertNotIn(src,sources)
                        sources.add(src)
                    self.assertTrue(np.all(f['label']!=f['decoy']))
                    d,v,a = f['limits'].T
                    self.assertTrue(np.all((d>.120)&(v<1.65)&(a<8)))
                    x = f['params'][:,:,[0,1,4,5,6,7]]
                    np.testing.assert_array_equal(x,np.repeat(x[:,:1],3,axis=1))
        self.assertEqual(len(sources),sum(SIZES.values()))

    def test_blind(self):
        data = load(900000)
        z,t,p = observe(data,900000)
        other = np.full_like(data[1],np.nan)
        for i,row in enumerate(t):
            other[i//3,i%3,row] = data[1][i//3,i%3,row]
        np.testing.assert_array_equal(observe((data[0],other,None,None),900000)[2],p)
        a = residual(z,t,p)[0]
        b = residual(z,t,p[:,:,::-1]+[.04,-.03])[0]
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)

    def test_replay(self):
        old,nets = previous(),models()
        cuts = json.loads((ROOT/'cuts.json').read_text())
        for base in (900000,1000000):
            data = load(base)
            obs = observe(data,base)
            pred,c = single_batch(obs,nets,old)
            for j in (1,44,345):
                one,_ = single_batch(tuple(a[j:j+1] for a in obs),nets,old)
                np.testing.assert_array_equal(one[0],pred[j])
            stats = json.loads((ROOT/f'{base}.json').read_text())
            for m,mode in enumerate(MODES):
                for j,name in enumerate(NAMES):
                    err = pred[m::3,j]!=data[2]
                    keep = c[m::3,j]>=cuts[name]
                    rank = release(c[m::3,j])
                    row = stats[mode][name]
                    self.assertEqual(rank.sum(),216)
                    self.assertEqual([(err&rank).sum(),err.sum(),keep.sum(),(err&keep).sum()],
                                     [row[k] for k in ('matched_wrong','forced','released','wrong')])
            self.assertEqual(flips(base),json.loads((ROOT/'audit.json').read_text())[str(base)])
