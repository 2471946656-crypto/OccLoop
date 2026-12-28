import unittest
import json
import numpy as np
import torch
from b27_model import SEEDS,load,labels,TRAIN
from b27_eval import quota,candidates,ROOT,N,B,TEST,R,BUDGETS,METHODS


class Audit(unittest.TestCase):
    def test_quota(self):
        rng = np.random.default_rng(27)
        for k in (*BUDGETS,15):
            for x in (rng.normal(size=N),np.ones(N)):
                y = x.copy()
                y[13:] += 100
                a,f = quota(x,[0,1],k)
                np.testing.assert_array_equal(a[:13],quota(y,[0,1],k)[0][:13])
                self.assertTrue((a.reshape(-1,B).sum(1)==k).all())
                self.assertFalse((f&~a).any())

    def test_prefix_and_labels(self):
        n = torch.tensor([[1,2,0,0],[0,0,0,0],[0,0,2,1],[0,1,3,4]])
        v,_ = labels(n,torch.zeros(4,dtype=torch.long),torch.tensor([[1,2,3]]*4))
        self.assertEqual(v.tolist(),[0,1,2,3])
        d = load(TEST[0],0)
        ref = candidates(d,23)
        clean = dict(pre=d['pre'][:,:1],ctx=d['ctx'],prefix=d['prefix'])
        for k,(score,b) in candidates(clean,23)[-1].items():
            np.testing.assert_array_equal(ref[-1][k][0],score)
            np.testing.assert_array_equal(ref[-1][k][1],b)

    def test_scenes(self):
        self.assertEqual(len({s+i for s in TRAIN+TEST for i in range(N)}),3600)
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

    def test_replay(self):
        cuts = json.loads((ROOT/'anchors.json').read_text())
        release = json.loads((ROOT.parent/'b25/anchors.json').read_text())
        idx = np.arange(N)
        for s in TEST:
            log = np.genfromtxt(ROOT/f'{s}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            self.assertEqual(len(log),len(SEEDS)*N*(1+len(METHODS)*len(BUDGETS)))
            d = load(s,0)
            y = d['y'].numpy()
            out = np.stack([load(s,r)['out'][:,0].numpy() for r in range(R)])
            stats = {}
            for seed in SEEDS:
                a,_,_,_,moves = candidates(d,seed)
                a = a.numpy()
                counts = (out.argmax(-1)==y[None,:,None]).sum(0)
                orig = counts[idx,a]
                opp = (orig==0)&(counts.max(1)>=3)
                sub = log[log['seed']==seed]
                for k in np.unique(sub['policy']):
                    rows = sub[sub['policy']==k]
                    np.testing.assert_array_equal(rows['scene'],s+idx)
                    np.testing.assert_array_equal(rows['truth'],y)
                    np.testing.assert_array_equal(rows['original'],a)
                    b = rows['chosen']
                    h = int(k[-1])
                    self.assertTrue(((b!=a).reshape(-1,B).sum(1)==h).all())
                    if h:
                        score,alt = moves[k[:-1]]
                        change,_ = quota(score,cuts[str(seed)][k[:-1]],h)
                        np.testing.assert_array_equal(b,np.where(change,alt,a))
                    z = out[:,idx,b]
                    guess = z.argmax(-1)
                    accept = np.stack([rows[f'release{j}'] for j in range(R)])
                    np.testing.assert_array_equal(guess,np.stack([rows[f'g{j}'] for j in range(R)]))
                    np.testing.assert_array_equal(accept.flatten(),quota(z.max(-1),release[f'mean{seed}'],15)[0])
                    self.assertTrue((accept.reshape(-1,B).sum(1)==15).all())
                    bad = guess!=y
                    flips = np.mean([bad[j]!=bad[l] for j in range(R) for l in range(j)],0)
                    n = counts[idx,b]
                    v = np.column_stack([opp,opp&(a!=b),opp&(n>=3),(orig>=3)&(n==0),
                                         bad.mean(0),bad.all(0),flips,2*(bad*accept).mean(0)])
                    stats.setdefault(k,[]).append(v.reshape(-1,B,8).sum(1))
            with np.load(ROOT/f'blocks{s}.npz') as blocks:
                for k,v in stats.items():
                    np.testing.assert_allclose(blocks[k][:,:8],np.mean(v,0))
