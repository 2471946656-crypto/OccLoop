import json
import unittest
import numpy as np
import torch
from b29_eval import policy,quota,ROOT,CAL,N,R,TEST,SEEDS
from b29_model import observations,restore,EARLY,TRAIN,load
from b292 import FOLLOW


class Audit(unittest.TestCase):
    def test_splits(self):
        splits = EARLY+TRAIN+CAL+TEST+FOLLOW
        self.assertEqual(len({s+i for s in splits for i in range(N)}),len(splits)*N)
        self.assertEqual(sum(v.numel() for v in restore(23).parameters()),2065)
        for s in TEST+FOLLOW:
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

    def test_prefix(self):
        cfg = json.loads((ROOT/'calibration.json').read_text())
        cfg['shared'] = json.loads((ROOT/'shared.json').read_text())
        d = load(FOLLOW[0],0)
        clean = dict(pre=d['pre'][:,:1],ctx=d['ctx'],prefix=d['prefix'])
        for seed in SEEDS:
            a,actions = policy(d,seed,cfg)
            b,ref = policy(clean,seed,cfg)
            np.testing.assert_array_equal(a,b)
            for k in actions:
                for x,y in zip(actions[k],ref[k]):
                    np.testing.assert_array_equal(x,y)

    def test_replay(self):
        cfg = json.loads((ROOT/'calibration.json').read_text())
        cuts = json.loads((ROOT.parent/'b25/anchors.json').read_text())
        for s in TEST+FOLLOW:
            if s in FOLLOW:
                cfg['shared'] = json.loads((ROOT/'shared.json').read_text())
            d,out = observations(s)
            y = d['y'].numpy()
            records = np.genfromtxt(ROOT/f'{s}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            self.assertEqual(len(records),N*3*(6+int(s in FOLLOW)))
            fixed = quota(d['pre'][:,0].amax(1).numpy(),cfg['fixed'],15)[0]
            self.assertTrue((fixed.reshape(-1,30).sum(1)==15).all())
            idx = np.arange(N)
            blocks = {}
            for seed in SEEDS:
                a,plans = policy(d,seed,cfg)
                old = out[:,idx,a].numpy()
                old_bad = old.argmax(-1)!=y
                retro = quota(old.max(-1),cuts[f'mean{seed}'],15)[0].reshape(R,N)
                for k,(b,p,c,mask) in plans.items():
                    rows = records[(records['method']==k)&(records['seed']==seed)]
                    chosen = np.where(mask,b,a)
                    np.testing.assert_array_equal(rows['scene'],s+idx)
                    np.testing.assert_array_equal(rows['fixed'],fixed)
                    np.testing.assert_array_equal(rows['truth'],y)
                    np.testing.assert_array_equal(rows['chosen'],chosen)
                    if k in ('auto','shared'):
                        np.testing.assert_array_equal(mask,plans['exact'][3]&(c[:,0]>0)&(c[:,1]>=0))
                    limit = mask.reshape(-1,30).sum(1)
                    self.assertTrue((limit<=3).all())
                    if k in ('exact','b28'):
                        self.assertTrue((limit==3).all())
                    z = out[:,idx,chosen].numpy()
                    g = z.argmax(-1)
                    np.testing.assert_array_equal(g,np.stack([rows[f'g{j}'] for j in range(R)]))
                    accept = quota(z.max(-1),cuts[f'mean{seed}'],15)[0].reshape(R,N)
                    np.testing.assert_array_equal(accept,np.stack([rows[f'release{j}'] for j in range(R)]))
                    self.assertTrue((accept.reshape(-1,30).sum(1)==15).all())
                    bad = g!=y
                    delta = old_bad.mean(0)-bad.mean(0)
                    gain = (old_bad.all(0)&(bad.sum(0)<=1)).astype(int)-(bad.all(0)&(old_bad.sum(0)<=1))
                    disagree = np.mean([bad[i]!=bad[j] for i in range(R) for j in range(i)],0)
                    m = np.column_stack([bad.mean(0),2*(fixed&bad).mean(0),2*(accept&bad).mean(0),
                                         2*(retro&bad).mean(0),bad.all(0),disagree,mask,delta,gain])
                    blocks.setdefault(k,[]).append(m.reshape(-1,30,9).sum(1))
            with np.load(ROOT/f'blocks{s}.npz') as f:
                for k,v in blocks.items():
                    np.testing.assert_allclose(np.mean(v,0),f[k][:,:9])

    def test_totals(self):
        for filename in ('summary','follow'):
            report = json.loads((ROOT/f'{filename}.json').read_text())
            m = report['metrics']
            for v in m.values():
                self.assertAlmostEqual((m['base']['wrong']-v['wrong'])*1800,v['gain'])
                self.assertAlmostEqual(v['rescues']-v['harms'],v['net'])
                diff = v['common_fixed']-v['common_broken']+v['removed_wrong']-v['added_wrong']
                self.assertAlmostEqual((m['base']['dynamic']-v['dynamic'])*900,diff)
