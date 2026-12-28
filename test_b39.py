import unittest
from b39 import (ROOT,np,torch,restore,infer,actions,load,release,json,dispatch,dp)
from b392 import schedule,common_list
from b33_dp import smooth
from b39_dp import TRAIN,CAL,TEST,combinations
from b392_bank import EXTRA


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_sources(self):
        sources = set()
        for j in (*TRAIN,*CAL,*TEST,*EXTRA):
            root = ROOT if j>=64 else ROOT.parent/'b38'
            with np.load(root/f'run{j}.npz') as f:
                for s in f['source']:
                    self.assertNotIn(s,sources)
                    sources.add(s)
        self.assertEqual(len(sources),68*160)

    def test_equivalent(self):
        z,x,*_ = load([64])
        z,x = z[:12],x[:12]
        for k in (2,3):
            grid = json.loads((ROOT/f'grid{k}.json').read_text())
            self.assertEqual(len(grid),2*len(list(combinations(range(9),k))))
            for p in combinations(range(9),k):
                orig = smooth(z,np.tile(p,(len(z),1)),x[:,p])
                np.testing.assert_allclose(dp(z,x,p),orig,rtol=1e-10,atol=1e-10)

    def test_no_future(self):
        for k in (2,3):
            z,x,*_ = load([64])
            plans,_,_ = actions(k)
            nets = restore(k)
            select,cost = infer(nets,z,x,plans)
            mask = np.full_like(x,np.nan)
            ix = np.arange(len(z))[:,None],np.array(plans)[select]
            mask[ix] = x[ix]
            a,b = infer(nets,z,mask,plans)
            np.testing.assert_array_equal(select,a)
            np.testing.assert_allclose(cost,b)
            no_exit = z.copy()
            no_exit[:,5:] = 0
            np.testing.assert_array_equal(select,infer(nets,no_exit,x,plans)[0])
            with np.load(ROOT/f'rollout{k}A.npz') as f:
                np.testing.assert_array_equal(select,f['adaptive'][:160])
                np.testing.assert_allclose(cost,f['costs'][np.arange(160),select])

    def test_replay(self):
        for file,report,k in [('jobs2','results2',2),('jobs3','results3',3),('follow','follow',2)]:
            data = np.genfromtxt(ROOT/f'{file}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            stats = json.loads((ROOT/f'{report}.json').read_text())
            for bank in 'AB':
                group = data[data['bank']==bank]
                for m in np.unique(group['method']):
                    r = group[group['method']==m]
                    err = r['pred']!=r['truth']
                    v = stats[bank][m]
                    self.assertEqual(len(set(r['seed'])),1600)
                    self.assertEqual(err.sum(),v['forced'])
                    self.assertEqual((err*r['fixed_list']).sum(),v['fixed_list'])
                    if file=='follow':
                        self.assertTrue(np.all((r['second']>3)&(r['second']<=8)))
                        self.assertEqual((err*r['common']).sum(),v['common'])
                        self.assertEqual((err*r['own']).sum(),v['own'])
                        for j in np.unique(r['run']):
                            np.testing.assert_array_equal(r['common'][r['run']==j],common_list(j))
                        own = r['own']
                    else:
                        self.assertTrue(all(int(t).bit_count()==k for t in r['ticks']))
                        self.assertEqual((err*r['release']).sum(),v['wrong'])
                        own = r['release']
                    for j in np.unique(r['run']):
                        idx = r['run']==j
                        self.assertEqual(own[idx].sum(),144)
                        np.testing.assert_array_equal(own[idx],release(r['confidence'][idx]))

    def test_conservative(self):
        for j,bank in [(84,'A'),(86,'B')]:
            z,x,y,_ = load([j])
            choices,_ = schedule(z[:,:5],x[:,3])
            plans,ref,_ = actions(2)
            with np.load(ROOT/f'follow{bank}.npz') as f:
                for key,act in choices.items():
                    np.testing.assert_array_equal(act,f[key][:160])
                    costs = dispatch(z,x,plans,act)
                    np.testing.assert_allclose(costs,f['costs'][np.arange(160),act])
