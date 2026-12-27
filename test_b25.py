import unittest
import json
import numpy as np
import torch
from b25_eval import ROOT,TEST,N,R,SEEDS,load,prefix,restore,quota
from b25_bank import TRAIN


class Audit(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(len({s+i for s in TRAIN+TEST for i in range(N)}),3600)
        for s in TEST:
            with np.load(ROOT/f'patch{s}_0.npz') as f:
                x = f['patch']
                self.assertEqual(f['twins'].sum(),120)
                for r in range(1,R):
                    with np.load(ROOT/f'patch{s}_{r}.npz') as v:
                        z = v['patch']
                        np.testing.assert_array_equal(x[:,:3],z[:,:3])
                        for k in ('env','perm','twins','eye','quads'):
                            np.testing.assert_array_equal(f[k],v[k])
                        self.assertTrue((x[:,3:]!=z[:,3:]).reshape(N,4,-1).any(-1).all())

    @torch.no_grad()
    def test_prediction(self):
        for s in TEST:
            d = load(s,0)
            clean = {k:d[k] for k in ('prefix','ctx','pre')}
            clean['pre'] = d['pre'][:,:1]
            for seed in SEEDS:
                net = restore(seed)
                self.assertEqual(sum(v.numel() for v in net.parameters()),1861)
                p,g,u = net.plan(prefix(clean))
                torch.testing.assert_close(p.sum(-1),torch.ones(N,4))
                with np.load(ROOT/f'prediction{s}_{seed}.npz') as f:
                    np.testing.assert_allclose(p.numpy(),f['p'],atol=1e-6)
                    mass = f['p'].reshape(N,4,2,5)
                    np.testing.assert_allclose(g.numpy(),mass.sum(2)@np.arange(5)/4-mass[:,:,1].sum(-1),atol=1e-6)
                    np.testing.assert_allclose(u.numpy(),mass.sum(2)@[0,.5,2/3,.5,0],atol=1e-6)

    def test_replay(self):
        cuts = json.loads((ROOT/'anchors.json').read_text())
        for s in TEST:
            log = np.genfromtxt(ROOT/f'{s}.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
            ds = [load(s,r) for r in range(R)]
            self.assertEqual(len(log),17*N*R)
            with np.load(ROOT/f'blocks{s}.npz') as blocks:
                for k in cuts:
                    a = log[log['method']==k].reshape(R,N)
                    self.assertTrue((a['action']==a['action'][0]).all())
                    for r,d in enumerate(ds):
                        v = a[r]
                        np.testing.assert_array_equal(v['scene'],s+np.arange(N))
                        np.testing.assert_array_equal(v['truth'],d['y'].numpy())
                        raw = d['rule'] if k=='rule' else d['out'][torch.arange(N),0,v['action'].copy()]
                        np.testing.assert_array_equal(raw.argmax(1).numpy(),v['raw'])
                        np.testing.assert_array_equal(np.where(v['keep'],v['pre'],v['raw']),v['guess'])
                        np.testing.assert_array_equal(quota(v['confidence'],cuts[k])[0],v['release'])
                        self.assertTrue((v['release'].reshape(-1,30).sum(1)==15).all())
                    bad = a['guess']!=a['truth']
                    flips = np.mean([bad[i]!=bad[j] for i in range(R) for j in range(i)],0)
                    np.testing.assert_allclose(flips.reshape(-1,30).mean(1),blocks[k][:,1])
                    np.testing.assert_allclose(bad.mean(0).reshape(-1,30).mean(1),blocks[k][:,0])
                    if k.startswith(('mean_gate','full')):
                        base = ('mean' if k.startswith('mean_gate') else 'risk')+k[-2:]
                        ref = log[log['method']==base].reshape(R,N)
                        np.testing.assert_array_equal(ref['action'],a['action'])
                        np.testing.assert_array_equal(ref['guess'],a['raw'])
