import itertools
import unittest
from b33 import np, load, acquire, encode, context, ROOT, PERM, INV, GRID, json
from b33_dp import smooth


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z,cls.x,_ = (v[:4] for v in load(420000))

    def test_causal(self):
        z,x = self.z,self.x
        other = z.copy()
        other[:,5:] = 999
        sigma = np.full(4,.012)
        np.testing.assert_array_equal(context(z,3,sigma),context(other,3,sigma))
        args = (3,np.arange(4)%3,sigma,True,123)
        ticks,p,_ = acquire(x,*args)
        changed = np.full_like(x,np.nan)
        idx = np.arange(4)[:,None],ticks
        changed[idx] = x[idx]
        np.testing.assert_array_equal(acquire(changed,*args)[1],p)
        np.testing.assert_allclose(encode(z,ticks,p,sigma)[0],encode(z,ticks,p[:,:,::-1],sigma)[0])

    def test_brute_force(self):
        ticks = np.array([[2,6]])
        z,p = self.z[:1],self.x[:1,[2,6]]
        cost = smooth(z,ticks,p)[0]
        seq = np.concatenate([z[0,3:5],p[0],z[0,5:7]])
        dt = np.diff([-.3,-.2,.25,.75,1.2,1.3])
        best = np.full(6,np.inf)
        for a,b,c in itertools.product(range(6),repeat=3):
            q = seq[np.arange(6)[:,None],PERM[[0,0,a,b,c,c]]]
            v = np.diff(q,axis=0)/dt[:,None,None]
            val = (2*(np.diff(v,axis=0)**2).sum((1,2))/(dt[:-1]+dt[1:])).sum()
            best[INV[c]] = min(best[INV[c]],val)
        np.testing.assert_allclose(cost,best)

    def test_primary(self):
        for b in [420000,430000]:
            data = np.genfromtxt(ROOT/f'{b}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            for key,methods in json.loads((ROOT/f'{b}.json').read_text()).items():
                k,mode = key.split('_')
                for m in ('memory','velocity','cubic','memory_active','velocity_active','cubic_active'):
                    r = data[(data['k']==int(k))&(data['mode']==mode)&(data['method']==m)]
                    self.assertEqual(len(set(r['seed'])),600)
                    self.assertEqual(r['release'].sum(),540)
                    self.assertTrue(all(int(t).bit_count()==int(k)-(mode=='loss') for t in r['tick_mask']))
                    self.assertEqual(((r['truth']!=r['prediction'])*r['release']).sum(),methods[m]['wrong'])

    def test_fusion(self):
        for b,report in json.loads((ROOT/'fusion.json').read_text()).items():
            with np.load(ROOT/f'fusion{b}.npz') as raw:
                for key,stats in report.items():
                    for m in ('dp','memory','fusion'):
                        rows = raw[key+'_'+m]
                        self.assertEqual(rows[:,2].sum(),540)
                        err = rows[:,0]!=rows[:,1]
                        self.assertEqual([(err*rows[:,2]).sum(),err.sum()],stats[m])
                    if 'noise' in key:
                        np.testing.assert_array_equal(raw[key+'_dp'],raw[key+'_fusion'])
