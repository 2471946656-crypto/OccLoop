import unittest
from b42 import summarize
from b42_fit import ROOT,np,json,torch,select,dataset,sequence
from b42_bank import TRAIN,CAL,TEST,release
from b422_bank import RUNS,fill,design,IDX
from b422_fit import costs,flatten,two
from b422 import compare,dp
from b423_bank import IDS,release as transfer_release,trajectory,images,P,extract
from b423 import stats


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_isolation(self):
        seen = set()
        with np.load(ROOT/'design.npz') as design_file:
            for j in (*TRAIN,*CAL,*TEST):
                with np.load(ROOT/f'run{j:02d}.npz') as f:
                    np.testing.assert_array_equal(f['common'],release(j))
                    np.testing.assert_array_equal(f['seed'],design_file['seeds'][j])
                    self.assertEqual(f['common'].sum(),72)
                    self.assertTrue((f['bounds'][:,:,0]>.12).all())
                    np.testing.assert_array_equal(f['params'][:,0,:5],f['params'][:,1,:5])
                    np.testing.assert_array_equal(f['params'][:,0,5],-f['params'][:,1,5])
                    # Original RNG stream is shared across views. Only view 0 has an identical prefix.
                    frames = f['frames']
                    np.testing.assert_array_equal(frames[:,0,:10,0],frames[:,1,:10,0])
                    self.assertFalse(seen.intersection(f['seed']))
                    seen.update(f['seed'])
        for j in RUNS:
            with np.load(ROOT/f'follow{j:02d}.npz') as f:
                self.assertFalse(seen.intersection(f['seed']))
                seen.update(f['seed'])
                np.testing.assert_array_equal(f['common'],design(j)[1])
        for j in range(64,192):
            folder = ROOT if j>=168 else ROOT.parent/('b41' if j>=152 else 'b40' if j>=104 else 'b39')
            with np.load(folder/f'{"transfer" if j>=168 else "run"}{j}.npz') as f:
                self.assertFalse(seen.intersection(f['source']))
                seen.update(f['source'])
        self.assertEqual(len(seen),54*80+20*80+128*160)

    def test_schedule(self):
        model = json.loads((ROOT/'models.json').read_text())
        report = json.loads((ROOT/'results.json').read_text())
        with np.load(ROOT/'policy.npz') as bank:
            self.assertEqual(summarize(bank),report['primary'])
            for i,j in enumerate(TEST):
                c,pred,_ = dataset(j)
                index = np.arange(80),sequence(j)
                selected = c[index]
                np.testing.assert_array_equal(bank['common'][i],release(j))
                np.testing.assert_array_equal(bank['pred'][i],pred[index])
                for stop in (23,80):
                    actions = select(selected[:stop,:5],selected[:stop,10],model)[0]
                    for k,act in actions.items():
                        np.testing.assert_array_equal(bank[k][i,:stop],act)
                    self.assertTrue((actions['risk']<=actions['b402']).all())

    def test_path_index(self):
        with np.load(ROOT/'transfer168.npz') as f:
            c = f['restored'][:16]
        z,a,b,ok = flatten(c)
        self.assertTrue(ok.all())
        score = costs(z,a,b)
        np.testing.assert_allclose(score[:,:,:,:2].sum(3).min(2),two(z,a,b,3,5),rtol=1e-5)
        model = json.loads((ROOT/'weights.json').read_text())
        base = compare(c,model)
        c[:,10] = c[:,10,[2,0,1]]
        c[:,11:] = c[:,11:,[1,0,2]]
        for k,p in compare(c,model).items():
            np.testing.assert_array_equal(p,base[k])

    def test_perception(self):
        report = json.loads((ROOT/'follow.json').read_text())
        with np.load(ROOT/'follow_policy.npz') as bank:
            for j in RUNS:
                with np.load(ROOT/f'follow{j:02d}.npz') as f:
                    c = f['centers']
                    restored = f['restored']
                    measured = np.isfinite(c).all((2,3))
                    np.testing.assert_array_equal(c[measured],restored[measured])
                    np.testing.assert_array_equal(dp(restored),bank['split'][j].ravel())
                    np.testing.assert_array_equal(bank['common'][j],f['common'])
            for k,row in report['results'].items():
                self.assertEqual(int(((bank[k]!=bank['truth'][:,:,None])*bank['common'][:,:,None]).sum()),row['errors'])

    def test_transfer(self):
        report = json.loads((ROOT/'transfer.json').read_text())
        model = json.loads((ROOT/'weights.json').read_text())
        with np.load(ROOT/'transfer_policy.npz') as f:
            b = {k:f[k] for k in f.files}
        self.assertEqual(stats(b,slice(None)),report['all'])
        for i,j in enumerate(IDS):
            with np.load(ROOT/f'transfer{j}.npz') as f:
                np.testing.assert_array_equal(f['common'],transfer_release(j))
                np.testing.assert_array_equal(f['common'],b['common'][i])
                np.testing.assert_array_equal(f['truth'],b['truth'][i])
                h = f['hom'][0]
                poly = f['poly'][0,:f['vertices'][0]]
                p = (f['params'][0],f['amplitude'][0],int(f['kind']))
                frames = images(f['seed'][0],p,P[f['truth'][0]],h,poly,True,trajectory)[0][IDX]
                np.testing.assert_array_equal(frames,f['frames'][0])
                c = extract(frames,h,3)[0]
                np.testing.assert_allclose(fill(c,frames,h),f['restored'][0])
                for k,pred in compare(f['restored'],model).items():
                    np.testing.assert_array_equal(pred,b[k][i].ravel())

    def test_locked_noise(self):
        import hashlib
        for j in TEST:
            with np.load(ROOT/f'locked{j}.npz') as f,np.load(ROOT/f'run{j:02d}.npz') as src:
                c = f['centers']
                np.testing.assert_array_equal(c[:,0,:10],c[:,1,:10])
                h = src['hom'][0]
                poly = src['poly'][0,:src['vertices'][0]]
                frames = np.stack([images(src['seed'][0],p,P[src['truth'][0]],h,poly,True,locked=True)[0]
                                   for p in src['params'][0]])
                np.testing.assert_array_equal(frames[0,:10],frames[1,:10])
                self.assertEqual(hashlib.sha256(frames.tobytes()).hexdigest(),f['sha256'][0])
        report = json.loads((ROOT/'locked.json').read_text())
        for k in ('primary','transfer'):
            with np.load(ROOT/f'locked_{k}.npz') as f:
                bank = {name:f[name] for name in f.files}
            row = summarize(bank) if k=='primary' else stats(bank,slice(None))
            self.assertEqual(row,report[k])
