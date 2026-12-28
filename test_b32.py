import json
import unittest
import numpy as np
from b31_scene import PERM,motion,T
from b32_bank import ROOT,TEST,GRID
from b32_reach import schedule,filter_paths,read,edges,propagate,INV
from b32_points import centers
from b32_eval import decisions,NAMES
from b322 import offset


class Audit(unittest.TestCase):
    def test_sensors(self):
        for s in TEST:
            o,x = read(s)
            with np.load(ROOT/f'tracks{s}.npz') as d:
                inv = np.linalg.inv(d['hom'])
                for j in range(10):
                    with np.load(ROOT/f'images{s}_{j:02}.npz') as v:
                        im = v['frames']
                    self.assertTrue((im[:,6:17]<60).all())
                    np.testing.assert_allclose(x[120*j],[centers(pair,inv) for pair in im[0,23:]])
                    for q in range(0,120,6):
                        if 600<=120*j+q<900:
                            group = im[q:q+6]
                            self.assertTrue((group[:,:23]==group[0,:23]).all())
                            self.assertEqual(len({z[23:].tobytes() for z in group}),6)

    def test_causality_and_truth(self):
        for s in TEST:
            o,x = read(s)
            y = np.load(ROOT/f'tracks{s}.npz')['label']
            with np.load(ROOT/f'paths{s}.npz') as f:
                for k in NAMES:
                    ticks = schedule(x,k)
                    np.testing.assert_array_equal(ticks,f[k+'_ticks'])
                    if k=='active':
                        self.assertEqual(ticks.shape[1],5)
                        self.assertTrue((np.diff(ticks,axis=1)>0).all())
                        blind = x.copy()
                        blind[:,3:] = np.nan
                        np.testing.assert_array_equal(ticks,schedule(blind,k))
                    allowed = filter_paths(o,x,ticks)
                    np.testing.assert_array_equal(allowed,f[k])
                    self.assertTrue(allowed[np.arange(len(y)),:,y].all())
                    self.assertTrue((np.diff(allowed.astype(int),axis=1)<=0).all())
                    changed = x.copy()
                    unseen = np.ones(x.shape[:2],bool)
                    unseen[np.arange(len(y))[:,None],ticks] = False
                    changed[unseen] = np.nan
                    np.testing.assert_array_equal(filter_paths(o,changed,ticks),allowed)
                    guess,act = decisions(f['p'],allowed,'joint')
                    self.assertTrue((guess[act]==np.broadcast_to(y[:,None],act.shape)[act]).all())
                self.assertFalse(decisions(f['p'],np.zeros_like(f['none']),'joint')[1].any())

    def test_dp_orientation_and_crossing(self):
        # Two disks exchanging centers along the same chord violate clearance.
        x = np.array([[[0.,0.],[.13,0.],[.40,0.]]])
        self.assertTrue(edges(x,x,.10,0.,0.,False)[0][0,0,2])
        self.assertFalse(edges(x,x,.10,0.,0.,True)[0][0,0,2])
        # Exhaustive paths on small windows, independent of vectorized DP.
        o,z = read(TEST[0])
        times = np.array([-.3,-.2,0,.125,.25,.375])
        errors = np.array([.007,.016,.007,.007,.007,.007])
        seq = np.concatenate([o[:20,3:5,...,:2].mean(2),z[:20,:4]],1)
        got = propagate(seq,times,errors,5)[:,0]
        for j,path in enumerate(seq):
            states = [(0,0)]
            for t in range(2,6):
                dt = times[t]-times[t-1]
                prev = times[t-1]-times[t-2]
                threshold = 4*(dt+prev)+(errors[t]+errors[t-1])/dt+(errors[t-2]+errors[t-1])/prev
                edge = edges(path[None,t-1],path[None,t],dt,errors[t-1],errors[t])[0][0]
                updated = []
                for hist in states:
                    a,b = hist[-2:]
                    v = (path[t-1,PERM[b]]-path[t-2,PERM[a]])/prev
                    for c in np.where(edge[b])[0]:
                        vel = (path[t,PERM[c]]-path[t-1,PERM[b]])/dt
                        if np.linalg.norm(vel-v,axis=1).max()<=threshold:
                            updated.append((*hist,c))
                states = updated
            self.assertEqual(set(np.where(got[j])[0]),{int(INV[h[-1]]) for h in states})

    def test_excursions(self):
        for j in range(5):
            with np.load(ROOT/f'stress{j}.npz') as f:
                z = f['frames']
                np.testing.assert_array_equal(z[:,[23,31]],z[:,[32,40]])
                for a,p,label in zip(f['amount'],f['params'],f['label']):
                    t = np.arange(-300,801)*.002
                    q = motion(t,p,PERM[label])
                    q[:,:,0] += offset(t,a)
                    v = np.diff(q,axis=0)/.002
                    self.assertGreater(np.linalg.norm(q-np.roll(q,1,axis=1),axis=2).min(),.12)
                    self.assertLess(np.linalg.norm(v,axis=2).max(),1.65)
                    self.assertLess(np.linalg.norm(np.diff(v,axis=0)/.002,axis=2).max(),8)
                    self.assertTrue((offset(T,a)[(T<=0)|(T>=1)]==0).all())
