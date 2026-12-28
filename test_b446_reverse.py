"""Independent replay via the portable NumPy model, and an exhaustive bound on a toy set."""
import itertools
import json
from pathlib import Path
import sys
import unittest
import numpy as np

BASE = Path(__file__).resolve().parent/'b44'
DATA = BASE/'axis'
ROOT = DATA/'reverse'
sys.path.insert(0,str(BASE/'edge'))
from occ_axis import OccLoopAxis, evidence
from occ_edge import dp, smooth
from kernels import P
sys.path.insert(0,str(ROOT))
from recount import SEEDS,collect


class Direction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(DATA/'design.npz') as f:
            cls.times = f['times'][:12]
            cls.moved = f['switched']
            cls.common = f['common']
        cls.report = json.loads((ROOT/'results.json').read_text(encoding='utf-8'))

    def test_transform(self):
        for key in ('stable','switched'):
            with np.load(ROOT/(key+'.npz')) as f:
                order,inv = f['order'],f['inverse']
                np.testing.assert_array_equal(order[order],np.arange(12))
                np.testing.assert_allclose(self.times[order]+self.times,1.)
                self.assertLess(float(f['max_cost_discrepancy']),1.e-9)
                for i,cls in enumerate(P):
                    np.testing.assert_array_equal(P[inv[i]][cls],np.arange(3))
                for method in ('anisodp','beta10'):
                    np.testing.assert_array_equal(f[method],f['reverse_'+method])
        np.testing.assert_array_equal(self.common.sum(1),np.full(128,72))

    def test_upper_bound(self):
        # Include rescue, harm, both wrong, no override, and both directions agreeing wrongly.
        y = np.array([1,0,2,0,0,1])
        a = np.zeros_like(y)
        f = np.array([1,1,1,0,1,1])
        r = np.array([0,0,0,1,1,1])
        replaced = np.flatnonzero((f!=a)&(f!=r))
        outcomes = []
        for mask in itertools.product((False,True),repeat=len(replaced)):
            pred = f.copy()
            ids = replaced[np.asarray(mask)]
            pred[ids] = a[ids]
            outcomes.append(int((pred!=y).sum()))
        self.assertEqual(min(outcomes),int(((f!=y)&((a!=y)|(f==r))).sum()))
        self.assertEqual(min(outcomes),2)

    def test_all_bound_counts(self):
        self.assertEqual(collect(),self.report)
        for tag,filename,sel in [('new','stable',slice(96)),('repeat','stable',slice(96,None)),
                                 ('switched','switched',slice(None))]:
            with np.load(ROOT/(filename+'.npz')) as d:
                use = d['common'][sel]
                y = d['truth'][sel][use,None]
                base = d['anisodp'][sel][use]
                for k in SEEDS:
                    f,r,g = [d[field][sel][use] for field in (k,'reverse_'+k,'guard_'+k)]
                    tab = self.report[tag][k]
                    correctable = (f!=r)&(base==y)
                    ceiling_err = (f!=y)&~correctable
                    self.assertEqual(int(ceiling_err.sum()),tab['best_possible_errors'])
                    self.assertEqual(int((g!=y).sum()),tab['guard_errors'])
                    self.assertEqual(int(((g!=y)&(f==y)).sum()),tab['blocked_rescue'])
                    self.assertEqual(int(((g==y)&(f!=y)).sum()),tab['blocked_harm'])
                    self.assertEqual(int(ceiling_err.all(1).sum()),tab['best_possible_persistent'])
                    self.assertTrue(np.all(ceiling_err<=(g!=y)))

    def test_quota(self):
        from quota import all_rows
        data = all_rows()
        self.assertEqual(data,json.loads((ROOT/'quota.json').read_text(encoding='utf-8')))
        for key in data:
            for name in SEEDS:
                ref = self.report[key][name]
                self.assertEqual(data[key][name]['net'],ref['veto_net'][0])
                self.assertEqual(data[key][name]['veto'],ref['veto'])
        with np.load(ROOT/'stable.npz') as r,np.load(DATA/'contrast/stable.npz') as z:
            h = r['axis']
            g = r['guard_axis']
            a = r['anisodp']
            y = r['truth']
            v = z['gain_original_axis']
            sets = r['common']
            saved,avg = 0,0.
            for i,j in itertools.product(range(96),range(4)):
                pool = [s for s in np.flatnonzero(sets[i]) if h[i,s,j]!=a[i,s,j]]
                q = sum(h[i,s,j]!=g[i,s,j] for s in pool)
                if q==0:
                    continue
                order = sorted(pool,key=lambda s:v[i,s,j,h[i,s,j]])
                delta = [int(y[i,s]==a[i,s,j])-int(y[i,s]==h[i,s,j]) for s in order]
                saved += sum(delta[:q])
                avg += sum(delta)*q/len(pool)
            self.assertEqual(data['new']['axis']['smallest_gain_net'],saved)
            self.assertAlmostEqual(data['new']['axis']['uniform_expectation'],avg)

    def test_portable_replay(self):
        # Build the reverse measurement by nearest complementary timestamp, with
        # the full source order restored only after causal inference.
        i = np.argmin(abs(self.times[:,None]+self.times[None,:]-1.),axis=1)
        revmap = np.array([P.tolist().index(p.argsort().tolist()) for p in P])
        fixed = np.broadcast_to(np.arange(128)[:,None],(128,80))
        for direction in (False,True):
            arr = []
            for j in range(128):
                with np.load(DATA/f'run{j:03d}.npz') as job:
                    c = job['restored'][:,[list(range(11))+[11+v] for v in range(4)]]
                x = c.reshape(-1,12,3,2)
                if direction:
                    x = x[:,i].copy()
                    x[...,1] *= -1
                z,m,v = evidence(x)
                scale = np.array([1.,np.sqrt(10.)])
                best = dp(smooth(x[:,:10])*scale,x[:,10]*scale,x[:,11]*scale).argmin(1)
                arr.append((z.reshape(80,4,6,17),m.reshape(80,4,16),v.reshape(80,4),best.reshape(80,4)))
            z,m,v,extra = map(np.stack,zip(*arr))
            for tag,order in [('stable',fixed),('switched',self.moved)]:
                net = OccLoopAxis(len(order)*4)
                pred = np.full((len(order),80,4),-1)
                start = pred.copy()
                for t,ix in enumerate(order.T):
                    state = net.step_scores(z[ix,t].reshape(-1,6,17),m[ix,t].reshape(-1,16),v[ix,t].ravel())
                    self.assertTrue(state['valid'].all())
                    pred[ix,t] = state['class_id'].reshape(-1,4)
                    start[ix,t] = state['initial'].reshape(-1,4)
                with np.load(ROOT/(tag+'.npz')) as f:
                    for k,a in [('axis',pred),('anisodp',start),('beta10',extra[:len(order)])]:
                        truth = f[('reverse_' if direction else '')+k]
                        np.testing.assert_array_equal(revmap[a] if direction else a,truth,err_msg=tag+' '+k)


if __name__=='__main__':
    unittest.main()
