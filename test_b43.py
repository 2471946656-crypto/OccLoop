import unittest
from b43_bank import design,ROOT,P,images,extract,fill,path,IDX,TEST,np
from b43_fit import torch,json,infer as first
from b43 import report as original,STRESS
from b432_fit import TRAIN,CAL,restore,infer
from b432 import report,IDS


def read(name):
    with np.load(ROOT/name) as f:
        return {k:f[k] for k in f.files}


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_design(self):
        seen = set()
        design_file = read('follow_design.npz')
        self.assertEqual(sorted([*TRAIN,*CAL]),[*TEST,*STRESS])
        self.assertFalse(set(IDS).intersection([*TRAIN,*CAL]))
        for j in range(124):
            with np.load(ROOT/f'run{j:02d}.npz') as f:
                seeds,keep = design(j)
                np.testing.assert_array_equal(f['seed'],seeds)
                np.testing.assert_array_equal(f['common'],keep)
                np.testing.assert_array_equal(design_file['common'][j],keep)
                self.assertEqual(keep.sum(),72)
                self.assertFalse(seen.intersection(seeds))
                seen.update(seeds)
                self.assertGreater(f['bounds'][:,0].min(),.12)
                self.assertGreater(f['bounds'][:,3].min(),0)
                self.assertLess(f['bounds'][:,2].max(),21)
                for p,y in zip(f['params'],f['truth']):
                    z = path([-.6,-.2,1.2,1.6],p,P[y])
                    order = z[:,:,0].argsort(1)
                    self.assertTrue((order[:2]==np.arange(3)).all())
                    self.assertTrue((order[2:]==P[y]).all())
        self.assertEqual(len(seen),124*80)

    def test_pixels(self):
        for j in (0,21,31,45,62,79,90,107,121):
            with np.load(ROOT/f'run{j:02d}.npz') as f:
                h = f['hom'][0]
                poly = f['poly'][0,:f['vertices'][0]]
                frames = images(f['seed'][0],f['params'][0],P[f['truth'][0]],h,poly,True,path,locked=True)[0][IDX]
                np.testing.assert_array_equal(frames,f['frames'][0])
                c = extract(frames,h,3)[0]
                np.testing.assert_allclose(fill(c,frames,h),f['restored'][0])

    def test_single_draw(self):
        net,m = restore()
        for j in (91,101,119):
            with np.load(ROOT/f'run{j:02d}.npz') as f:
                z = f['restored'][:8]
            before,prob = infer(z,net,m)
            z[:,12:] = np.nan
            after,risk = infer(z,net,m)
            for k in before:
                np.testing.assert_array_equal(before[k][:,0],after[k][:,0])
            for k in prob:
                np.testing.assert_allclose(prob[k][:,0],risk[k][:,0],atol=1e-6)

    def test_replay(self):
        net,m = restore()
        initial = json.loads((ROOT/'model.json').read_text())
        for ids,file in [([*TEST,*STRESS],'policy.npz'),(IDS,'follow_policy.npz')]:
            b = read(file)
            for i,j in enumerate(ids):
                with np.load(ROOT/f'run{j:02d}.npz') as f:
                    for k in ['seed','common','truth']:
                        np.testing.assert_array_equal(b[k][i],f[k])
                    if j<88:
                        a,q = first(f['restored'],initial)
                        aux = dict(prob=q)
                    else:
                        a,aux = infer(f['restored'],net,m)
                    for k,val in {**a,**aux}.items():
                        np.testing.assert_allclose(b[k][i],val,atol=1e-6)
            if file=='policy.npz':
                ref = json.loads((ROOT/'results.json').read_text())
                self.assertEqual(original({k:x[:32] for k,x in b.items()},initial['rate']),ref['main'])
            else:
                ref = json.loads((ROOT/'follow.json').read_text())
                self.assertEqual(report(b,m['prior']),ref['all'])
                for name,r in ref['all']['results'].items():
                    e = b[name]!=b['truth'][:,:,None]
                    self.assertEqual(e[b['common']].sum(),r['errors'])
                    self.assertEqual(e[b['common']].all(1).sum(),r['persistent'])
                    self.assertEqual(r['rescued']-r['harmed'],r['saved'][0])

    def test_old_cases(self):
        data = json.loads((ROOT/'cases.json').read_text())
        self.assertEqual(data['selected'],15)
        with np.load('b42/transfer_policy.npz') as f:
            bad = (f['learned']!=f['truth'][:,:,None]).all(2)&f['common']
            self.assertEqual(int(bad.sum()),15)
            self.assertTrue((f['learned'][bad]==f['learned'][bad,:1]).all())
