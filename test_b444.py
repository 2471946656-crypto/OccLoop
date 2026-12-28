import json
import unittest
import numpy as np
import torch
from b44_evidence import singles
from b443_bank import file as old_file
from b444 import (MAIN,TRAD,FIXED,HISTORY,ABLATE,Trial,SUITES,ALL,NAMES,report,evaluate)
from b444_bank import file,design,generator,scenario,TIMES,TIME,OUT,P,limits,progress
from b444_physics import nuisance,tracks,BANK,measured
from b444_mix import predict,representation,restore,combine,logprob
from b444_policy import Mixer

torch.set_num_threads(2)


class Structure(unittest.TestCase):
    def test_gaussian(self):
        rng = np.random.default_rng(4440)
        tr = rng.normal(size=(5,1,10,3))*.14
        for cfg in BANK.values():
            b,e,shear,shift,twist = cfg
            score = nuisance(tr,cfg)[0]
            for j in range(10):
                d,m,g,q,r = tr[:,0,j]
                zero = np.zeros(3)
                unit = np.ones(3)
                a = np.stack([np.r_[.365*d,zero],np.r_[zero,.245*d],
                              np.r_[shear*q,shear*r],np.r_[zero,twist*q],
                              np.r_[shift*unit,zero],np.r_[zero,.45*shift*unit]]).T
                var = np.r_[.060+b*abs(d),.032+e*abs(d)]**2
                cov = np.diag(var)+a@a.T
                s = np.r_[m-.5*d,g-.27*d]
                expected = -.5*(np.linalg.slogdet(cov)[1]+s@np.linalg.solve(cov,s)+r@r/.041**2)
                self.assertAlmostEqual(expected,score[j],places=8)

    def test_locks(self):
        with np.load(OUT/'design.npz') as f:
            seeds,mask = map(np.stack,zip(*(design(j) for j in ALL)))
            np.testing.assert_array_equal(f['seed'],seeds)
            np.testing.assert_array_equal(f['common'],mask)
            np.testing.assert_array_equal(f['times'],TIMES)
            self.assertTrue((mask.sum(1)==72).all())
        with np.load(OUT/'splits.npz') as f:
            values = np.concatenate([seeds.ravel(),f['fit'],f['val'],f['cal']])
        self.assertEqual(len(values),(192+368)*80)
        self.assertEqual(len(values),len(np.unique(values)))
        self.assertEqual(len(MAIN),88)
        self.assertEqual(len(TRAD),80)
        self.assertEqual(len(set(MAIN+ABLATE)),len(MAIN+ABLATE))

    def test_endpoints(self):
        p = np.full((20,3),.08)
        p[9] = .31
        p[10] = .65
        p[11] = .32
        t = np.linspace(0,1,10001)[:,None]
        for k in range(4):
            p[8] = k
            z = progress(t,p)
            np.testing.assert_allclose(z[[0,-1]],np.array([[0]*3,[1]*3]),atol=1e-12)
            self.assertTrue(abs(np.diff(z,axis=0)[[0,-1]]).max()<1.e-6)

    def test_isolation(self):
        with np.load(old_file(91)) as f:
            c = singles(f['restored'])[:24]
        engine = Trial()
        pred,aux = engine(c)
        self.assertTrue(set(MAIN+ABLATE)<=set(pred))
        solo,extra = engine(c[:1])
        for k in pred:
            self.assertEqual(solo[k][0],pred[k][0],msg=k)
        for k in ['gate_weight','prob']:
            np.testing.assert_allclose(aux[k][0],extra[k][0],atol=3.e-6)
        with self.assertRaises(AssertionError):
            engine(c[:,:11])
        c[0,11,2] = np.nan
        scores,data = engine(c[:1])
        self.assertFalse(data['ok'][0])
        self.assertTrue(all(a.item()==-1 for a in scores.values()))

    def test_consensus(self):
        rng = np.random.default_rng(4441)
        z = rng.normal(size=(150,6,len(NAMES)))
        z[:,4] = 10.
        row = dict(logit=z,hard=z[:,:,:len(BANK)],ok=np.ones(len(z),bool))
        pred,a = Mixer().solve(row)
        self.assertTrue((pred['gate']==4).all())
        self.assertTrue(a['unanimous'].all())
        np.testing.assert_allclose(a['gate_weight'].sum(1),1.,atol=1.e-10)
        np.testing.assert_allclose(a['prob'].sum(1),1.,atol=1.e-10)

    def test_class_permutation(self):
        with np.load(old_file(72)) as f:
            row = measured(singles(f['restored'])[:96])
        net,cfg = restore('gate')
        q = np.array([3,1,4,0,5,2])
        score,w = predict(row,net,cfg)
        _,_,lp = representation(row['logit'],cfg)
        np.testing.assert_allclose(np.exp(score),(np.exp(lp)*w[:,None,:]).sum(2),atol=2.e-7)
        z,m = predict(dict(logit=row['logit'][:,q]),net,cfg)
        np.testing.assert_allclose(w,m,atol=1.e-6)
        np.testing.assert_allclose(score[:,q],z,atol=1.e-5)


class Recorded(unittest.TestCase):
    def test_results(self):
        with np.load(OUT/'policy.npz') as f:
            b = {k:f[k] for k in f.files}
        with np.load(OUT/'design.npz') as f:
            for key in ('seed','common'):
                np.testing.assert_array_equal(f[key],b[key])
        src = json.loads((OUT/'results.json').read_text())
        self.assertEqual(src,json.loads(json.dumps(report(b,src['names']))))
        np.testing.assert_allclose(b['prob'].sum(-1),1.,atol=1e-7)
        np.testing.assert_allclose(b['gate_weight'].sum(-1),1.,atol=1e-7)
        for tag,ids,groups in SUITES:
            mask = b['common'][ids]
            truth = b['truth'][ids][mask,None]
            pred = b['gate'][ids][mask]
            same = b['unanimous'][ids][mask]
            self.assertTrue((pred[same]==b['initial'][ids][mask][same]).all())
            for k in src['names']:
                old = b[k][ids][mask]
                data = src[tag]['metrics'][k]
                self.assertEqual(int((old!=truth).sum()),data['errors'])
                self.assertEqual(int((old!=truth).all(1).sum()),data['persistent'])
                self.assertEqual(int(((old==truth)&(pred!=truth)).sum()),data['harm'])
                self.assertEqual(int(((old!=truth)&(pred==truth)).sum()),data['rescue'])
                self.assertEqual(data['saved'][0],data['rescue']-data['harm'])
                self.assertEqual((old<0).sum(),(~b['ok'][ids][mask]).sum())

    def test_tracks(self):
        for j in ALL:
            with np.load(file(j)) as f:
                b = f['bounds']
                self.assertTrue((b[:,0]>.12).all() and (b[:,1]<2.6).all())
                self.assertTrue((b[:,2]<21).all() and (b[:,3]>0.).all())
                i = j%80
                fn,trajectory = generator(j)
                p,y,bnd,n = fn(f['seed'][i],scenario(j))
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
