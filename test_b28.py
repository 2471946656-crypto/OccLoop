import json
import unittest
import numpy as np
import torch
from b28_model import EARLY,TRAIN,load,state,SEEDS
from b28_eval import plans,ROOT,TEST,N,R,quota
from b28_audit import audit


class Audit(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(len({s+i for s in EARLY+TRAIN+TEST for i in range(N)}),5400)
        self.assertEqual(state(torch.arange(5)).tolist(),[0,1,1,2,2])
        for s in TEST:
            with np.load(ROOT/f'patch{s}_0.npz') as f:
                x = f['patch']
                self.assertEqual(f['twins'].sum(),120)
                for r in range(1,R):
                    with np.load(ROOT/f'patch{s}_{r}.npz') as v:
                        for k in ('env','perm','twins','eye','quads'):
                            np.testing.assert_array_equal(f[k],v[k])
                        z = v['patch']
                        np.testing.assert_array_equal(x[:,:3],z[:,:3])
                        self.assertTrue((x[:,3:]!=z[:,3:]).reshape(N,4,-1).any(-1).all())

    def test_planning(self):
        cuts = json.loads((ROOT/'anchors.json').read_text())
        d = load(TEST[0],0)
        clean = dict(pre=d['pre'][:,:1],ctx=d['ctx'],prefix=d['prefix'])
        for seed in SEEDS:
            a,p = plans(clean,seed,cuts)
            for k,v in plans(d,seed,cuts)[0].items():
                np.testing.assert_array_equal(a[k],v)
            np.testing.assert_allclose(p['rescue'],p['prior'][:,0,None]*p['conditional'][:,:,0,2])
            np.testing.assert_allclose(p['harm'],p['prior'][:,2,None]*p['conditional'][:,:,2,0])
            idx = np.arange(N)
            b = a['net']
            expected = ((p['rescue']-p['harm'])[idx,b]>.01)&(p['gain'][idx,b]>=0)
            np.testing.assert_array_equal(a['auto'],np.where(expected,b,a['base']))

    def test_replay(self):
        cuts = json.loads((ROOT/'anchors.json').read_text())
        release = json.loads((ROOT.parent/'b25/anchors.json').read_text())
        for s in TEST:
            v = np.genfromtxt(ROOT/f'{s}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            self.assertEqual(len(v),N*6*3)
            ds = [load(s,r) for r in range(R)]
            y = ds[0]['y'].numpy()
            out = np.stack([d['out'][:,0].numpy() for d in ds])
            blocks = {}
            for seed in SEEDS:
                actions,_ = plans(ds[0],seed,cuts)
                a = actions['base']
                np.testing.assert_array_equal(a!=actions['auto'],a!=actions['same_slots'])
                i = np.arange(N)
                n = (out.argmax(-1)==y[None,:,None]).sum(0)
                old = n[i,a]
                opp = (old==0)&(n.max(1)>=3)
                for k,b in actions.items():
                    z = v[(v['method']==k)&(v['seed']==seed)]
                    np.testing.assert_array_equal(z['scene'],s+i)
                    np.testing.assert_array_equal(z['truth'],y)
                    np.testing.assert_array_equal(z['source'],a)
                    np.testing.assert_array_equal(z['chosen'],b)
                    changed = (a!=b).reshape(-1,30).sum(1)
                    self.assertTrue((changed<=3).all())
                    if k in ('b27','net','rescue'):
                        self.assertTrue((changed==3).all())
                    image = out[:,i,b]
                    guess = image.argmax(-1)
                    np.testing.assert_array_equal(guess,np.stack([z[f'g{j}'] for j in range(R)]))
                    accept = np.stack([z[f'release{j}'] for j in range(R)])
                    self.assertTrue((accept.reshape(-1,30).sum(1)==15).all())
                    np.testing.assert_array_equal(accept.flatten(),quota(image.max(-1),release[f'mean{seed}'],15)[0])
                    bad = guess!=y
                    fixed = (old==0)&(bad.sum(0)<=1)
                    lost = (old>=3)&bad.all(0)
                    row = np.column_stack([a!=b,opp,fixed,lost,fixed.astype(int)-lost,bad.mean(0),
                                           bad.all(0),2*(bad*accept).mean(0)])
                    blocks.setdefault(k,[]).append(row.reshape(-1,30,8).sum(1))
            with np.load(ROOT/f'blocks{s}.npz') as f:
                for k,rows in blocks.items():
                    np.testing.assert_allclose(f[k][:,:8],np.mean(rows,0))

    def test_release(self):
        d = json.loads((ROOT/'release.json').read_text())
        for s in TEST:
            self.assertEqual(audit(s),d[str(s)])
