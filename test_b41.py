import unittest
from b412 import (np, ROOT, RUNS, json, thresholds, monitor, stream, lists,
                  outcomes, decide, torch)
from b41_bank import DOMAINS, release, extract, images, PERMS, path
from b41 import load


class Verify(unittest.TestCase):
    def test_isolation(self):
        seen = set()
        for j in range(64,168):
            folder = ROOT.parent/'b39' if j<104 else ROOT.parent/'b40' if j<152 else ROOT
            with np.load(folder/f'run{j}.npz') as f:
                for s in f['source']:
                    self.assertNotIn(s,seen)
                    seen.add(s)
        for d,nruns in [('combined',32),('two',16),('four',16)]:
            for j in range(nruns):
                with np.load(ROOT/f'{d}_{j:02d}.npz') as f:
                    n = DOMAINS[d][0]
                    self.assertGreater(f['bounds'][:,0].min(),.095 if n==4 else .119)
                    self.assertGreater(f['bounds'][:,3].min(),0)
                    for s,p,y in zip(f['seed'],f['params'],f['truth']):
                        self.assertNotIn(s,seen)
                        seen.add(s)
                        perm = PERMS[n][y]
                        x = path([-.3,-.2,1.2,1.3],p,perm)[:,:,0]
                        for i in range(4):
                            np.testing.assert_array_equal(x[i].argsort(),np.arange(n) if i<2 else perm)

    def test_images(self):
        for d,(n,_,noisy) in DOMAINS.items():
            with np.load(ROOT/f'{d}_00.npz') as f:
                h = f['hom'][0]
                frames = f['frames'][0]
                poly = f['poly'][0,:f['vertices'][0]]
                replay = images(f['seed'][0],f['params'][0],PERMS[n][f['truth'][0]],h,poly,noisy)[0]
                np.testing.assert_array_equal(frames,replay)
                x,views = extract(frames,h,n)
                np.testing.assert_array_equal(f['valid'][0],views)
                np.testing.assert_allclose(x,f['centers'][0])
                if noisy:
                    self.assertFalse(np.array_equal(frames[11],frames[13]))

    def test_primary(self):
        report = json.loads((ROOT/'results.json').read_text())
        shared = None
        for d,(n,*_) in DOMAINS.items():
            seed,y,keep,c,valid = load(d)
            np.testing.assert_array_equal(keep,np.concatenate([release(n,j) for j in range(RUNS)]))
            if n==3:
                if shared is None:
                    shared = seed,y,keep
                np.testing.assert_array_equal(shared,(seed,y,keep))
            with np.load(ROOT/f'{d}_policy.npz') as f:
                np.testing.assert_array_equal(f['common'],keep)
                pred = outcomes(c)
                np.testing.assert_array_equal(pred,f['pred'])
                available = valid[:,:7].any(2).all(1)&valid[:,10].any(1)
                np.testing.assert_array_equal(pred>=0,available[:,None,None]&valid[:,11:].any(2).reshape(pred.shape))
                for key,row in report[d]['results'].items():
                    sel = pred[np.arange(len(c)),:,f[key]][keep]
                    self.assertEqual((sel!=y[keep,None]).sum(),row['errors'])
                    self.assertEqual((sel<0).sum(),row['failed'])

    def test_history(self):
        torch.set_num_threads(2)
        report = json.loads((ROOT/'follow.json').read_text())
        with np.load(ROOT/'reference.npz') as f:
            bounds = thresholds(f['calibration'])
            ref,cut = (f['mu'],f['scale'],f['precision']),f['cutoff']
        with np.load(ROOT/'follow_policy.npz') as f:
            for j in range(RUNS):
                seed,truth,c = stream(j)
                np.testing.assert_array_equal(seed,f['seed'][j])
                np.testing.assert_array_equal(truth,f['truth'][j])
                np.testing.assert_array_equal(lists(j),f['common'][j])
                np.testing.assert_array_equal(lists(j).reshape(3,80).sum(1),[72]*3)
                np.testing.assert_array_equal(outcomes(c),f['pred'][j])
                act,_,dist,_ = decide(c[:,:5],c[:,10],ref,cut)
                for key in act:
                    np.testing.assert_array_equal(act[key],f[key][j])
                for stop in [17,80,99,160,187,240]:
                    med,veto = monitor(dist[:stop],*bounds)
                    np.testing.assert_allclose(f['median'][j,:stop],med)
                    np.testing.assert_array_equal(act['b402'][:stop]*(~veto),f['rolling'][j,:stop])
            keep = f['common']
            for k,row in report['all']['results'].items():
                chosen = np.take_along_axis(f['pred'],f[k][:,:,None,None],axis=3)[...,0]
                self.assertEqual((chosen[keep]!=f['truth'][keep,None]).sum(),row['errors'])
                self.assertEqual(row['rescued']-row['harmed'],report['all']['results']['fixed']['errors']-row['errors'])
