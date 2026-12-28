import unittest
from b40_noise import (np,ROOT,read,draws,two,TRAIN,CAL,TEST,P,R,features,combinations)
from b40_bank import release_list
from b402 import EXTRA,schedule,torch,json
from b39_dp import dp


class Verify(unittest.TestCase):
    def test_split(self):
        sources = set()
        for j in (*TRAIN,*CAL,*TEST,*EXTRA):
            path = ROOT if j>=104 else ROOT.parent/'b39'
            with np.load(path/f'run{j}.npz') as f:
                for s in f['source']:
                    self.assertNotIn(s,sources)
                    sources.add(s)
        self.assertEqual(len(sources),88*160)

    def test_dp(self):
        z,x,*_ = read(128)
        for i,j in combinations(range(9),2):
            np.testing.assert_allclose(two(z,x[:,i],x[:,j],i,j),dp(z,x,(i,j)),atol=1e-10)

    def test_future(self):
        torch.set_num_threads(2)
        for j,name in [(128,'A'),(130,'B')]:
            z,x,y,_ = read(j)
            grid,future,_,_ = draws(j,x)
            f = features(np.repeat(z[:,:5],P,0),grid[:,:,3].reshape(-1,3,2),3)[1]
            with np.load(ROOT/f'noise{j}.npz') as file:
                np.testing.assert_allclose(f,file['features'].reshape(len(f),-1))
                pred = file['pred']
            with np.load(ROOT/f'follow{name}.npz') as bank:
                selected = schedule(f)[0]['b402']
                np.testing.assert_array_equal(selected,bank['b402'][:len(f)])
            for rep in (0,7,15):
                for idx,k in enumerate((5,6)):
                    tmp = np.full_like(x,np.nan)
                    tmp[:,3] = grid[:,1,3]
                    tmp[:,k] = future[:,1,rep,idx]
                    np.testing.assert_array_equal(dp(z,tmp,(3,k)).argmin(1),pred[:,1,rep,idx])
                    self.assertTrue(np.all(np.isfinite(tmp[:,k])))
            self.assertFalse(np.array_equal(future[:,:,0],future[:,:,1]))

    def test_lists_and_replay(self):
        for runs,result,file,policy,mask in [(TEST,'results','jobs','policy','release'),
                                             (EXTRA,'follow','follow','follow','follow_release')]:
            report = json.loads((ROOT/f'{result}.json').read_text())
            rows = np.genfromtxt(ROOT/f'{file}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            for b,name in enumerate('AB'):
                ids = [j for j in runs if (j//2)%2==b]
                with np.load(ROOT/f'{mask}.npz') as masks:
                    for j in ids:
                        np.testing.assert_array_equal(masks[str(j)],release_list(j))
                keep = np.repeat(np.concatenate([release_list(j) for j in ids]),P)
                self.assertEqual(keep.sum(),1728*P)
                errors = []
                for j in ids:
                    with np.load(ROOT/f'noise{j}.npz') as f:
                        errors.append((f['pred']!=f['truth'][:,None,None,None]).reshape(-1,R,2))
                err = np.concatenate(errors)
                sub = rows[rows['bank']==name]
                with np.load(ROOT/f'{policy}{name}.npz') as f:
                    for method in np.unique(sub['method']):
                        r = sub[sub['method']==method]
                        np.testing.assert_array_equal(r['common'],keep)
                        np.testing.assert_array_equal(r['seed'],f['seed'])
                        np.testing.assert_array_equal(r['tick'],f[method]+5)
                        expected = np.where(r['tick'][:,None]==5,err[:,:,0],
                                            np.where(r['tick'][:,None]==6,err[:,:,1],f['other_errors']))
                        np.testing.assert_array_equal(expected.sum(1),r['errors'])
                        stats = report[name][method]
                        self.assertEqual(expected[keep].sum(),stats['errors'])
                        self.assertEqual(stats['help']-stats['harm'],report[name]['fixed']['errors']-stats['errors'])
