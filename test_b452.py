import unittest
import numpy as np
from b451_grid import design as old
from b452_grid import ROOT,LAWS,SCENES,design,V,A
from b452_bank import carrier,path,choose
from b452_fit import load
from b452_policy import bundle,decode,BRANCHES
from b452_score import execute,observed,counts,contrast


class Checks(unittest.TestCase):
    def test_disjoint(self):
        prior = np.concatenate([a.ravel() for k,a in old().items() if k.endswith('_seed')])
        new = design()
        seeds = np.concatenate([new[d+'_seed'].ravel() for d in LAWS])
        self.assertEqual(len(np.unique(seeds)),800)
        self.assertFalse(np.isin(seeds,prior).any())
        for d in LAWS:
            np.testing.assert_array_equal(new[d+'_keep'].sum(1),18)

    def test_wave(self):
        t = np.arange(-.23,1.631,.001)
        for seed in range(900,930):
            a = choose(seed,'W')[0]
            x = path(a[None],'W',t)[0]
            vel = np.diff(x,axis=0)*1000
            acc = np.diff(vel,axis=0)*1000
            self.assertLess(np.linalg.norm(vel,axis=2).max(),V)
            self.assertLess(np.linalg.norm(acc,axis=2).max(),A)
            self.assertGreater(np.linalg.norm(x-np.roll(x,1,1),axis=2).min(),.1369)

    def test_exact_translation(self):
        cfg,norm,meta = load()
        rng = np.random.default_rng(45299)
        x = rng.normal(size=(12,12,3,2))
        dx = rng.normal(size=(12,12,1,2))
        a,b = [bundle(v,cfg) for v in (x,x+dx)]
        for k in a['centered']:
            np.testing.assert_allclose(a['centered'][k],b['centered'][k],atol=1e-9)
        for idx in ('dp_index','model_index'):
            x1 = decode(a,norm,meta[idx])
            x2 = decode(b,norm,meta[idx])
            np.testing.assert_array_equal(x1,x2)

    def test_bank_and_calls(self):
        cfg,norm,meta = load()
        h = design()['hom']
        r = [carrier(seed,'W',h) for seed in range(900,905)]
        for a in r:
            clean,shift,ghost,both,stale,near = a['observed']
            np.testing.assert_allclose(shift-clean,both-ghost,atol=1e-12)
            for other in (ghost,stale,near):
                idx = np.arange(4)%2!=a['side']
                np.testing.assert_array_equal(clean[idx],other[idx])
        x = np.stack([a['restored'] for a in r])
        data,names = execute(x,cfg,norm,meta)
        data.update({k:np.array([a[k] for a in r]) for k in ('side','truth','uncertain')})
        for d,pair in enumerate(observed(x)[:12]):
            z = bundle(pair[None],cfg)
            dp,model,choice = decode(z,norm,meta['model_index'])
            for key,out in [('model',model),('matched',dp),('model_choice',choice)]:
                self.assertEqual(data[key][0,d//2,d%2],out[0])
        result = counts(data,names)
        self.assertEqual(result['carriers'],len(r))
        check = contrast(data,'both','model','matched',20)
        self.assertEqual(check['lost']-check['saved'],
                         result['both']['model']['errors']-result['both']['matched']['errors'])

    def test_development_selection(self):
        cfg,norm,meta = load()
        with np.load(ROOT/'development.npz') as f:
            err,twice = f['errors'],f['persistent']
            for method,key in enumerate(['dp_index','model_index']):
                order = sorted((sum(v),max(v),sum(t),i) for i,(v,t) in
                               enumerate(zip(err[method],twice[method])))
                self.assertEqual(order[0][-1],meta[key])


if __name__=='__main__':
    unittest.main()
