"""B44.3 independent checks for physical models, policy limits and recorded evidence."""
import unittest
import numpy as np
import json
import torch
from b443 import OUT,MAIN,TRAD,HISTORY,ABLATE,SUITES,ALL,TEST,report,summary,holm,evaluate,Trial
from b443_dev import observed
from b443_model import restore, apply, LABELS
from b443_policy import decide
from b443_physics import nuisance, BUNDLE
from b443_bank import design,progress,file,generator,scenario,TIME,TIMES,limits,P
from b44_evidence import singles
from b442_bank import file as previous
from b442 import holm as legacy_holm

torch.set_num_threads(2)


class Structure(unittest.TestCase):
    def test_cost(self):
        rng = np.random.default_rng(44354)
        d,z = rng.normal(size=(2,1,16,3))
        sigma = rng.uniform(.03,.12,d.shape)
        m,t = .5,.365
        a,b = nuisance(d,z,sigma,m,t)
        for j,(x,v,s) in enumerate(zip(d[0],z[0],sigma[0])):
            # Compare with direct 3x3 Gaussian covariance matrices.
            cov = np.diag(s*s)+t*t*np.outer(x,x)
            precision = np.linalg.inv(cov)
            error = v-m*x
            expected = .5*(np.linalg.slogdet(cov)[1]+error@precision@error)
            self.assertAlmostEqual(expected,a[0,j],places=8)
            total = 0.
            for i in range(3):
                q = np.arange(3)!=i
                other = np.linalg.inv(cov[q][:,q])
                e = error[i]-cov[i,q]@other@error[q]
                var = cov[i,i]-cov[i,q]@other@cov[q,i]
                total += .5*(np.log(var)+e*e/var)
            self.assertAlmostEqual(total,b[0,j],places=8)

    def test_clock(self):
        p = np.full((18,3),.25)
        p[10] = .18
        p[11] = .83
        p[12] = .42
        t = np.linspace(0.,1.,10001)[:,None]
        for k in range(4):
            p[8] = k
            z = progress(t,p)
            np.testing.assert_allclose(z[[0,-1]],np.array([[0]*3,[1]*3]),atol=1e-12)
            self.assertTrue(abs(np.diff(z,axis=0)).max()<.001)
            self.assertTrue(abs(np.diff(z,axis=0)[[0,-1]]).max()<1e-6)

    def test_input(self):
        with np.load(previous(16)) as f:
            c = singles(f['restored'])[:24]
        trial = Trial()
        pred,aux = trial(c)
        x,p = trial(c[:1])
        for key in pred:
            self.assertEqual(pred[key][0],x[key][0])
        for key in ('prob','prior','delta'):
            np.testing.assert_allclose(aux[key][0],p[key][0],atol=5e-5)
        c[0,10,1] = np.nan
        scores,aux = trial(c[:1])
        self.assertFalse(aux['ok'][0])
        self.assertTrue(all(v[0]==-1 for v in scores.values()))
        with self.assertRaises(AssertionError):
            trial(c[:,:11])

    def test_reproduction(self):
        with np.load(previous(19)) as f:
            c = singles(f['restored'])
        pred,aux = Trial()(c)
        paired = {'b44':'b44','b442':'joint','hard_template':'kinetic_hard','dp':'dp','fitted':'fitted',
                  'soft_template':'kinetic','mixed_template':'expanded','b432':'b432','linear':'linear'}
        with np.load('b44/joint/policy.npz') as f:
            for new,old in paired.items():
                np.testing.assert_array_equal(pred[new],f[old][19].ravel(),err_msg=new)
        self.assertTrue((pred['capped'][aux['margin']>4]==pred['initial'][aux['margin']>4]).all())
        np.testing.assert_allclose(aux['prob'].sum(-1),1.,atol=1e-7)
        self.assertEqual(len(MAIN),len(set(MAIN)))
        self.assertFalse(set(MAIN)&set(ABLATE))
        self.assertTrue(set(MAIN+ABLATE)<=set(pred))

    def test_randomization(self):
        rng = np.random.default_rng(37)
        for n in [8,24]:
            d = {k:rng.integers(-80,80,n) for k in 'abcdefghijk'}
            self.assertEqual(holm(d),legacy_holm(d))

    def test_previous_separate(self):
        with np.load(OUT/'design.npz') as f:
            seed,mask = map(np.stack,zip(*(design(j) for j in ALL)))
            np.testing.assert_array_equal(f['seed'],seed)
            np.testing.assert_array_equal(f['common'],mask)
            self.assertTrue((mask.sum(1)==72).all())
            self.assertEqual(len(np.unique(seed)),len(ALL)*80)
        for name in ['design','splits']:
            with np.load('b44/joint/'+name+'.npz') as f:
                for key in (['seed'] if name=='design' else f.files):
                    self.assertEqual(np.intersect1d(seed,f[key]).size,0)


class Record(unittest.TestCase):
    def test_all(self):
        with np.load(OUT/'policy.npz') as f:
            b = {k:f[k] for k in f.files}
        stats = json.loads((OUT/'results.json').read_text())
        self.assertEqual(stats,json.loads(json.dumps(report(b,stats['names']))))
        with np.load(OUT/'design.npz') as f:
            np.testing.assert_array_equal(f['common'],b['common'])
            np.testing.assert_array_equal(f['seed'],b['seed'])
        for tag,ids,families in SUITES:
            valid = b['common'][ids]
            y = b['truth'][ids][valid,None]
            model = b['capped'][ids][valid]
            self.assertFalse(stats[tag]['policy']['violations'])
            for k in stats['names']:
                a = b[k][ids][valid]
                x = stats[tag]['metrics'][k]
                self.assertEqual(int((a!=y).sum()),x['errors'])
                self.assertEqual(int((a!=y).all(1).sum()),x['persistent'])
                self.assertEqual(int(((a==y)&(model!=y)).sum()),x['harm'])
                self.assertEqual(int(((a!=y)&(model==y)).sum()),x['rescue'])
                self.assertEqual(x['saved'][0],x['rescue']-x['harm'])
                self.assertEqual((a<0).sum(),(~b['ok'][ids][valid]).sum())

    def test_path_limits(self):
        for j in ALL:
            with np.load(file(j)) as f:
                i = j%80
                b = f['bounds']
                self.assertTrue((b[:,0]>.12).all() and (b[:,1]<2.6).all())
                self.assertTrue((b[:,2]<21).all() and (b[:,3]>0.).all())
                fn,trajectory = generator(j)
                p,y,record,n = fn(f['seed'][i],scenario(j))
                np.testing.assert_array_equal(f['params'][i],p)
                self.assertEqual(f['truth'][i],y)
                z = trajectory(TIME,p,P[y])
                np.testing.assert_allclose(limits(z),b[i])
                self.assertLessEqual(abs(z[...,0]).max(),.72)

    def test_replay(self):
        b,names = evaluate()
        with np.load(OUT/'policy.npz') as f:
            self.assertEqual(set(f.files),set(b))
            for key,a in b.items():
                np.testing.assert_array_equal(f[key],a,err_msg=key)


if __name__=='__main__':
    unittest.main()
