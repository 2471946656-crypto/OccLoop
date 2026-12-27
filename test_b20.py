import ast
import csv
import json
import unittest
import numpy as np
import torch
from b20_scene import SPLITS,patches,sample,fixture,mapping,surfaces
from b20_net import ROOT,PERM,assignment,load,restore,SEEDS
from b202 import trained,align


class Metal(unittest.TestCase):
    def test_fixture(self):
        seen = set()
        for s,n in SPLITS+[(217000,720),(218000,240),(219000,400),(220000,400),(221000,400),(222000,360)]:
            self.assertFalse(seen.intersection(range(s,s+n)))
            seen.update(range(s,s+n))
            with np.load(ROOT/f'{s}.npz') as f:
                frames = f['frames']
                self.assertEqual(frames.shape,(n,2,2,2,96,128,3))
                self.assertEqual(f['covered'].shape,(2,96,128,3))
                for sl in (slice(0,2),slice(n-2,n)):
                    np.testing.assert_array_equal(patches(frames[sl],f['quads']),f['patches'][sl])
                self.assertTrue((np.sort(f['perm'],axis=1)==np.arange(3)).all())
                if s>=217000:
                    ref = f['reference']
                    self.assertTrue(np.all(ref<=f['patches']))
                    self.assertGreater((ref!=f['patches']).mean(),.1)

    def test_no_spec(self):
        bg,q,eye = fixture(None)
        maps = mapping(q)
        for s in (217000,219000,220000):
            off,ids,grain,_ = sample(s,s,bg,maps,eye,'off')
            with np.load(ROOT/f'{s}.npz') as f:
                np.testing.assert_array_equal(ids,f['perm'][0])
                np.testing.assert_array_equal(grain,f['clean'][0])
                np.testing.assert_array_equal(patches(off[None],q)[0],f['reference'][0])

    def test_twins(self):
        for v in surfaces(np.random.default_rng(7),True,True):
            np.testing.assert_array_equal(v[0],v[1])
            np.testing.assert_array_equal(v[0],v[2])
        with np.load(ROOT/'215000.npz') as f:
            p = f['perm']
            np.testing.assert_array_equal((p[:,None]==PERM).all(-1).sum(0),[60]*6)
            clean = f['clean']
            np.testing.assert_array_equal(clean[:,0,0],clean[:,1,2])

    def test_order(self):
        matrix = torch.eye(3)[torch.from_numpy(PERM)]
        torch.testing.assert_close(assignment(matrix).argmax(1),torch.arange(6))
        rng = torch.Generator().manual_seed(123)
        a = torch.randn((6,3,2,12,12),generator=rng)
        b = torch.stack([v[p] for v,p in zip(a,PERM)])
        torch.testing.assert_close(align(torch.stack([a,b],1)).argmax(1),torch.arange(6))

    @torch.no_grad()
    def test_causal_and_equivariant(self):
        x = load(218000)[0][:4]
        for net in (restore(20),trained(20)):
            z,details,*_ = net(x)
            y = x.clone()
            y[:,1] = 0
            torch.testing.assert_close(net(y)[1][:,0],details[:,0])
            y = x.clone()
            y[:,1] = x[:,1,[1,2,0]]
            new = net(y)[0]
            order = (PERM[:,None,[1,2,0]]==PERM).all(-1).argmax(-1)
            torch.testing.assert_close(new[:,order],z,atol=1e-5,rtol=1e-5)

    def test_scores(self):
        for prefix,sets in [('',[212000,213000,215000]),('follow',[214000,215000,219000,220000])]:
            for s in sets:
                data = json.loads((ROOT/f'{prefix}{s}.json').read_text())
                with np.load(ROOT/f'{s}.npz') as inputs:
                    truth = inputs['perm']
                rec = {k:{} for k in data['counts']}
                with (ROOT/f'{prefix}{s}.csv').open() as f:
                    for r in csv.DictReader(f):
                        k = r['method']
                        i = int(r['seed'])-s
                        self.assertNotIn(i,rec[k])
                        scores = np.array(ast.literal_eval(r['scores']))
                        p = scores.argmax()
                        self.assertEqual(p,int(r['guess']))
                        self.assertAlmostEqual(float(r['margin']),float(np.float32(np.diff(np.sort(scores)[-2:])[0])),places=5)
                        np.testing.assert_array_equal(PERM[int(r['truth'])],truth[i])
                        rec[k][i] = int(np.array_equal(PERM[p],truth[i]))
                        self.assertEqual(rec[k][i],int(r['correct']))
                for k,v in rec.items():
                    self.assertEqual(set(v),set(range(len(truth))))
                    self.assertEqual(sum(v.values()),data['counts'][k])
                for k,rate in data['rates'].items():
                    methods = [k] if k in rec else [k+str(i) for i in SEEDS]
                    observed = np.mean([sum(rec[m].values())/len(truth) for m in methods])
                    self.assertAlmostEqual(observed,rate)

    def test_transfer(self):
        thresholds = json.loads((ROOT/'policy.json').read_text())
        for s in (221000,222000):
            with np.load(ROOT/f'{s}.npz') as f:
                truth = f['perm']
                if s==222000:
                    np.testing.assert_array_equal(f['clean'][:,0,0],f['clean'][:,1,2])
            data = json.loads((ROOT/f'check{s}.json').read_text())
            with (ROOT/f'check{s}.csv').open() as f:
                rows = list(csv.DictReader(f))
            for k,metrics in data['methods'].items():
                sub = [r for r in rows if r['method']==k]
                self.assertEqual([int(r['seed'])-s for r in sub],list(range(len(truth))))
                z = np.float32([ast.literal_eval(r['scores']) for r in sub])
                ok = (PERM[z.argmax(1)]==truth).all(1)
                margin = np.diff(np.sort(z,axis=1)[:,-2:]).flatten()
                accept = margin>thresholds[k]
                half = np.argsort(-margin,kind='stable')[:len(z)//2]
                self.assertEqual(int(ok.sum()),metrics['correct'])
                self.assertEqual(int(accept.sum()),metrics['accepted'])
                self.assertEqual(int((accept&~ok).sum()),metrics['wrong'])
                self.assertEqual(int((~ok[half]).sum()),metrics['top_half_wrong'])
