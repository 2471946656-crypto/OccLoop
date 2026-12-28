import json
import unittest
import numpy as np
import torch
from b31_scene import ROOT,PERM,T,SPLITS,bounds,render
from b31_model import features,predict,read,SEEDS,VARIANTS
from b31_eval import confidence_set
from b31_observe import extract


class Audit(unittest.TestCase):
    def test_sequences(self):
        seen = set()
        for s,(n,k) in SPLITS.items():
            with np.load(ROOT/f'tracks{s}.npz') as f:
                seeds = set(f['seed'].tolist())
                self.assertTrue(seen.isdisjoint(seeds))
                seen |= seeds
                self.assertEqual(len(seeds),n+2*k)
                self.assertEqual(len(f['label']),n+12*k)
                params,label,hom = f['params'],f['label'],f['hom']
                limits = f['bounds']
            for j in range(0,len(label),30):
                ok,check = bounds(params[j],PERM[label[j]])
                self.assertTrue(ok)
                np.testing.assert_allclose(check,limits[j])
            x,_ = read(s)
            for m,path in enumerate(sorted(ROOT.glob(f'images{s}_*.npz'))):
                with np.load(path) as f:
                    imgs = f['frames']
                self.assertTrue((imgs[:,(T>=0)&(T<=1)]<60).all())
                np.testing.assert_allclose(extract(imgs[0],hom),x[120*m].numpy(),atol=1e-6)
                for j in range(0,120,6):
                    start = m*120+j
                    if start<n:
                        continue
                    self.assertEqual(set(label[start:start+6]),set(range(6)))
                    group = imgs[j:j+6]
                    if start<n+k*6:
                        self.assertTrue((group==group[0]).all())
                    else:
                        self.assertEqual(len({im.tobytes() for im in group}),6)

    def test_causal(self):
        x,_ = read(350000)
        x = x[:20]
        for t in range(1,5):
            y = x.clone()
            y[:,5+t:] = 0
            for k in VARIANTS:
                f = features(x,k)
                z = features(y,k)
                torch.testing.assert_close(f[:,:t],z[:,:t])
                np.testing.assert_allclose(predict(f,k,31)[:,:t],predict(z,k,31)[:,:t],atol=1e-6)

    def test_release(self):
        for s in (350000,360000):
            x,y = read(s)
            r = json.loads((ROOT/f'{s}.json').read_text())
            with np.load(ROOT/f'posterior{s}.npz') as f:
                p = f['joint']
            np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
            sets = confidence_set(p)
            self.assertTrue(((p*sets).sum(-1)>=.95-1e-6).all())
            self.assertTrue((p[:,600:900].max(-1)<.9).all())
            self.assertAlmostEqual((p[:,600:900].argmax(-1)==y.numpy()[None,600:900,None]).mean(),1/6)
            feature = features(x,'joint')
            for j,seed in enumerate(SEEDS):
                np.testing.assert_allclose(predict(feature,'joint',seed),p[j],atol=1e-6)
            ids = np.arange(0,600,2)
            scores = p[:,ids].max(-1)
            time = (scores>=.90).argmax(-1)
            acted = scores.max(-1)>=.90
            label = np.take_along_axis(p[:,ids].argmax(-1),time[:,:,None],axis=-1)[:,:,0]
            error = (label!=y.numpy()[ids])&acted
            self.assertAlmostEqual(error.sum()/acted.sum(),r['regular_twin']['joint']['commit_error'])

    def test_hidden_paths(self):
        for s in (350000,360000):
            with np.load(ROOT/f'witness{s}.npz') as f:
                feasible = f['feasible']
            with np.load(ROOT/f'tracks{s}.npz') as f:
                truth = f['label'][:600:2]
            self.assertTrue(feasible[np.arange(300),truth].all())
            self.assertTrue((feasible.sum(1)>=2).all())
