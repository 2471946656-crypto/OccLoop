"""Checks for the association space, policy isolation, simulation and reported effects."""
import json
import unittest
from itertools import product
import numpy as np
import torch
from b442 import (MAIN, NEW, TRAD, PREV, TEST, RECHECK, OUT, JointPolicy, evaluate, evaluate_policy,
                  file, score, summary, holm)
from b442_bank import path, progress, design, P, TIMES, TIME, limits
from b442_path import BUNDLE, combine, infer, Paths
from b442_classical import grid, SCALES, LATERAL, MODES
from b442_cal import kinetic, restore, estimate
from b44_evidence import singles

torch.set_num_threads(2)


class Structure(unittest.TestCase):
    def test_exact_sum(self):
        # Independent small reference without BUNDLE indexing.
        self.assertEqual(len(np.unique(BUNDLE,axis=0)),216)
        rng = np.random.default_rng(441234)
        z = rng.normal(size=(3,3,3,3,2))
        expected = []
        for p in P:
            ans = 0.
            for u,v in product(P,repeat=2):
                r = np.array([z[i,u[i],v[i],p.argsort()[i]] for i in range(3)])
                tied = np.exp(r.sum(0)).mean()
                free = sum(np.exp(sum(r[i,m[i]] for i in range(3)))
                           for m in product(range(2),repeat=3))/8.
                ans += (tied+free)/2
            expected.append(np.log(ans))
        got = combine(torch.tensor(z.reshape(1,81,2))).numpy()[0]
        np.testing.assert_allclose(got,expected,atol=1.e-11)

    def test_motion_endpoints(self):
        p = np.full((17,3),.25)
        p[9] = .42
        t = np.linspace(0,1,10001)[:,None]
        for k in range(4):
            p[8] = k
            f = progress(t,p)
            np.testing.assert_allclose(f[[0,-1]],np.array([[0]*3,[1]*3]),atol=1.e-12)
            self.assertTrue(np.max(abs(np.diff(f,axis=0)[[0,-1]]))*10000<.003)
            if k in (0,3):
                self.assertTrue(np.diff(f,axis=0).min()>-1.e-11)
            elif k==1:
                self.assertLess(f.min(),0.)
            else:
                self.assertGreater(f.max(),1.)

    def test_locks(self):
        with np.load(OUT/'splits.npz') as f:
            seeds = [f[k] for k in ('fit','val','cal')]
        with np.load(OUT/'design.npz') as f:
            raw,common = map(np.stack,zip(*(design(j) for j in [*TEST,*RECHECK])))
            np.testing.assert_array_equal(f['seed'],raw)
            np.testing.assert_array_equal(f['common'],common)
            np.testing.assert_array_equal(f['times'],TIMES)
        self.assertTrue((common.sum(1)==72).all())
        all_seeds = np.concatenate([*seeds,raw.ravel()])
        self.assertEqual(len(np.unique(all_seeds)),(152+128)*80)

    def test_reflection_and_assignment(self):
        with np.load('b44/run024.npz') as f:
            c = singles(f['restored'])[:32]
        net,_ = restore('joint')
        z = infer(net,c)
        perturbed = c.copy()
        perturbed[:,10] = c[:,10,[2,1,0]]
        perturbed[:,11] = c[:,11,[1,2,0]]
        np.testing.assert_allclose(z,infer(net,perturbed),atol=2.e-5)
        np.testing.assert_allclose(z,infer(net,c*np.array([-1,1])),atol=2.e-5)
        q = np.array([1,2,0])
        perm = c.copy()
        perm[:,5:10] = c[:,5:10,q]
        indices = [np.where((P==p[q]).all(1))[0][0] for p in P]
        np.testing.assert_allclose(z,infer(net,perm)[:,indices],atol=2.e-5)

    def test_expanded_geometry(self):
        with np.load('b44/run024.npz') as f:
            c = singles(f['restored'])[:64]
        fast = grid(c)
        keys = [(s,l,m) for s in SCALES for m in MODES for l in LATERAL]
        selected = json.loads((OUT/'expanded.json').read_text())[0][-1]
        for i in [0,73,206,329,keys.index(tuple(selected))]:
            np.testing.assert_array_equal(fast[:,i],kinetic(c,keys[i]).argmax(1))

    def test_single_bundle(self):
        policy = JointPolicy()
        with np.load('b44/run012.npz') as f:
            c = singles(f['restored'])[:32]
        sample = c[:1].copy()
        estimates,extra = policy(c)
        standalone,single = policy(sample)
        for k in estimates:
            self.assertEqual(estimates[k][0],standalone[k][0])
        for k in ('prob','gain'):
            np.testing.assert_allclose(extra[k][0],single[k][0],atol=2.e-5)
        sample[0,10,1,0] = np.nan
        pred,aux = policy(sample)
        self.assertFalse(aux['ok'].item())
        self.assertTrue(all(row.item()==-1 for row in pred.values()))
        with self.assertRaises(AssertionError):
            policy(c[:,:11])

    def test_signed_test(self):
        h = holm(dict(up=np.ones(8,dtype=int),flat=np.zeros(8,dtype=int)))
        self.assertEqual(h['up']['holm'],2/256)
        self.assertEqual(h['flat']['holm'],1.0)


class Recorded(unittest.TestCase):
    def test_recorded(self):
        results = json.loads((OUT/'results.json').read_text())
        with np.load(OUT/'policy.npz') as f:
            b = {k:f[k] for k in f.files}
        with np.load(OUT/'design.npz') as f:
            for k in ['seed','common']:
                np.testing.assert_array_equal(b[k],f[k])
        self.assertEqual(results,json.loads(json.dumps(score(b,results['names']))))
        # Verify the release list and all correction accounting without reusing the report.
        for tag,idx in [('unseen',TEST),('repeat',RECHECK)]:
            keep = b['common'][idx]
            y = b['truth'][idx][keep,None]
            j = b['joint'][idx][keep]
            stats = results[tag]
            for k in results['names']:
                a = b[k][idx][keep]
                m = stats['metrics'][k]
                self.assertEqual((y!=a).sum(),m['errors'])
                self.assertEqual(((y!=a)&(y==j)).sum(),m['rescue'])
                self.assertEqual(((y==a)&(y!=j)).sum(),m['harm'])
                self.assertEqual(m['rescue']-m['harm'],m['saved'][0])
                self.assertEqual(((a!=y).all(1)).sum(),m['persistent'])
                self.assertEqual((a<0).sum(),(~b['ok'][idx][keep]).sum())
        self.assertEqual(results['unseen']['trials'],27648)

    def test_intervention(self):
        from b442_audit import report
        from b44_evidence import RULES
        with np.load(OUT/'policy.npz') as f:
            b = {k:f[k] for k in [*RULES,'b44','joint','joint_solo','truth','common','ok','prob']}
        with np.load(OUT/'audit.npz') as f:
            a = {k:f[k] for k in f.files}
        with np.load(OUT/'residual.npz') as f:
            y = f['prediction']
        np.testing.assert_array_equal(y[-1],b['joint_solo'])
        for name,idx in [('unseen',TEST),('repeat',RECHECK)]:
            self.assertEqual(json.loads((OUT/'audit.json').read_text())[name],report(b,a,idx))
            errors = ((y[:,idx]!=b['truth'][idx][None,:,:,None])&b['common'][idx][None,:,:,None])
            self.assertEqual(json.loads((OUT/'residual.json').read_text())[name]['errors'],
                             errors.sum((1,2,3)).tolist())

    def test_tracks(self):
        for j in TEST:
            with np.load(file(j)) as f:
                bounds = f['bounds']
                self.assertTrue((bounds[:,0]>.12).all() and (bounds[:,1]<2.6).all())
                self.assertTrue((bounds[:,2]<21).all() and (bounds[:,3]>0.).all())
                i = j%80
                z = path(TIME,f['params'][i],P[f['truth'][i]])
                np.testing.assert_allclose(bounds[i],limits(z))
                self.assertLessEqual(abs(z[...,0]).max(),.72)

    def test_replay(self):
        b,names = evaluate()
        with np.load(OUT/'policy.npz') as f:
            self.assertEqual(set(f.files),set(b))
            for key,a in b.items():
                np.testing.assert_array_equal(f[key],a,err_msg=key)


if __name__=='__main__':
    unittest.main()
