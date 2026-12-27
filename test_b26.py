import json
import unittest
import numpy as np
import torch
from b26_eval import plans,load,TEST,ROOT,N,R,quota,SEEDS
from b26_model import TRAIN,labels,restore


class Audit(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(len(set(s+i for s in TRAIN+TEST for i in range(N))),3600)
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

    @torch.no_grad()
    def test_before(self):
        d = load(TEST[0],0)
        ref = {k:a for k,a,_ in plans(d)}
        for k in ('extra','out','y','twins','rule','rank'):
            del d[k]
        d['pre'][:,1] = torch.nan
        d['action'][:,1] = -1
        for k,a,_ in plans(d):
            torch.testing.assert_close(a,ref[k])
        _,rescue = labels(torch.tensor([[0,1,3,4]]))
        self.assertEqual(rescue.nonzero().tolist(),[[0,0,2],[0,0,3]])

    @torch.no_grad()
    def test_replay(self):
        cuts = json.loads((ROOT/'anchors.json').read_text())
        for s in TEST:
            a = np.genfromtxt(ROOT/f'{s}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            self.assertEqual(len(a),19*R*N)
            ds = [load(s,r) for r in range(R)]
            with np.load(ROOT/f'blocks{s}.npz') as blocks:
                for k,action,net in plans(ds[0]):
                    z = a[a['method']==k].reshape(R,N)
                    for r,d in enumerate(ds):
                        v = z[r]
                        np.testing.assert_array_equal(v['scene'],s+np.arange(N))
                        np.testing.assert_array_equal(v['truth'],d['y'].numpy())
                        np.testing.assert_array_equal(v['action'],action.numpy())
                        raw = d['rule'] if k=='rule' else d['out'][torch.arange(N),0,action]
                        np.testing.assert_array_equal(v['raw'],raw.argmax(1).numpy())
                        if k.startswith(('both','correct')):
                            pred = net.correct(d['pre'][:,0],raw)
                            np.testing.assert_array_equal(v['guess'],pred.argmax(1).numpy())
                        np.testing.assert_array_equal(v['release'],quota(v['confidence'],cuts[k])[0])
                        self.assertTrue((v['release'].reshape(-1,30).sum(1)==15).all())
                    bad = z['truth']!=z['guess']
                    flips = np.mean([bad[i]!=bad[j] for i in range(R) for j in range(i)],0)
                    metrics = np.stack([bad.mean(0),bad.all(0),flips,(bad*z['release']).mean(0)*2],1)
                    np.testing.assert_allclose(metrics.reshape(-1,30,4).mean(1),blocks[k][:,:4])

    @torch.no_grad()
    def test_carry(self):
        for s in TEST:
            x = np.genfromtxt(ROOT/f'carry{s}.csv',delimiter=',',names=True,dtype=int)
            for r in range(R):
                d = load(s,r)
                a,b = d['action'].T
                self.assertTrue((a!=b).all())
                old = d['pre'][:,1]
                later = d['out'][torch.arange(N),1,b]
                for seed in SEEDS:
                    v = x[(x['seed']==seed)&(x['repeat']==r)]
                    new = restore(seed).correct(d['pre'][:,0],old)
                    for k,m in [('raw_carry',old),('corrected_carry',new)]:
                        g = (later*m.clamp_min(1e-7).sqrt()).argmax(1)
                        np.testing.assert_array_equal(g.numpy(),v[k])
