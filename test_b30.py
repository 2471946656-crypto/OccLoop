import json
import unittest
from pathlib import Path
import numpy as np
import torch
from b21_scene import crop,episode,latent
from b30_bank import TEST,N,R,ROOT,geometry,render
from b30_eval import read,probes,lookahead
from b30_probe import TRAIN,DEV,METHODS,SEEDS,Probe
from b30_cache import extract,prefix,restore,cues,posterior


class Audit(unittest.TestCase):
    def test_partitions_and_inputs(self):
        self.assertEqual(len({s+i for s in TRAIN+DEV+TEST for i in range(N)}),9000)
        for s in TEST:
            with np.load(ROOT/f'patch{s}_0.npz') as f:
                x = f['patch']
                q,e = f['quads'],f['eye']
                self.assertEqual(f['twins'].sum(),N//5)
                self.assertTrue((q>=0).all() and (q<[128,96]).all())
                np.testing.assert_allclose(e[2,:,1,0],[.32,.32])
                np.testing.assert_allclose(e[3,:,1,0],[-.32,.32])
                np.testing.assert_allclose(e[4,:,:,1]-e[1,:,:,1],-.07,atol=1e-6)
                with np.load(ROOT/f'frames{s}.npz') as h:
                    # Legacy crop expects seven acquisitions, only score the native prefix.
                    frames = h['frames']
                    ref = crop(frames[:,[0,1,2,2,2,2,2]],q[:2])
                    np.testing.assert_array_equal(x[:,:3],ref[:,:3])
                for r in range(1,R):
                    with np.load(ROOT/f'patch{s}_{r}.npz') as t:
                        z = t['patch']
                        np.testing.assert_array_equal(z[:,:3],x[:,:3])
                        self.assertTrue((z[:,3:]!=x[:,3:]).reshape(N,8,-1).any(-1).all())

    def test_material(self):
        for s in TEST:
            with np.load(ROOT/f'cache{s}.npz') as f:
                for i in np.where(f['twins'])[0]:
                    mat = latent(s+int(i),237000+s%10000,True,True)[0]
                    for v in mat:
                        np.testing.assert_array_equal(v,np.broadcast_to(v[0],v.shape))
            checks = json.loads((ROOT/f'perm{s}.json').read_text())
            self.assertTrue(all(c['unique']==(1 if c['twin'] else 6) for c in checks))

    @torch.no_grad()
    def test_planning(self):
        for s in TEST:
            with np.load(ROOT/f'patch{s}_0.npz') as f,np.load(ROOT/f'cache{s}.npz') as c:
                z = torch.from_numpy(f['patch'][:48,:7]).float().mean(-1)/255
                z[:,3:] = 0
                base = extract(z)
                d = dict(pre=torch.from_numpy(posterior(base,22))[:,:1],ctx=base['ctx'],prefix=cues(z[:,:3]))
                a = restore(23).plan(prefix(d))[1].argmax(1)
                np.testing.assert_array_equal(a.numpy(),c['action'][:48])
            for r in range(R):
                with np.load(ROOT/f'patch{s}_{r}.npz') as f,np.load(ROOT/f'combo{s}_{r}.npz') as g:
                    with np.load(ROOT/f'cache{s}.npz') as c:
                        np.testing.assert_array_equal(g['patch'][:,0],f['patch'][np.arange(N),3+c['action']])

    def test_statistics(self):
        report = json.loads((ROOT/'report.json').read_text())['groups']['all']
        y,t,a,p,h = read()
        self.assertEqual(int(t.sum()),360)
        self.assertAlmostEqual(h[:,np.arange(len(a)),a].mean(),report['success']['planned'])
        self.assertAlmostEqual(lookahead(h[:,:,:4]).mean(),report['success']['cross4'])
        self.assertAlmostEqual(h.mean(0).max(1).mean(),report['success']['oracle8'])
        for k,v in report['outcomes'].items():
            self.assertAlmostEqual(report['success']['probe']+v['repair']-v['damage'],report['success'][k])
        for k in METHODS:
            for seed in SEEDS:
                with np.load(ROOT/f'{k}{seed}.npz') as f:
                    net = Probe(k)
                    net.load_state_dict({key:torch.from_numpy(f[key]) for key in net.state_dict()})
                    self.assertTrue(np.isfinite(f['pred']).all())
                    self.assertEqual(f['pred'].shape,(1800,4))
