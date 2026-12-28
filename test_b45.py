"""Run from the repository root with python -m unittest test_b45."""
import unittest
from itertools import product,permutations

import numpy as np
from b45_bank import carrier,render
from b45_bounds import envelope,integrated_cap
from b45_dp import solve,velocity,tables
from b45_external import anonymize,approach,infer
from b45_grid import ROOT, PAIRS, TIMES, P, design, file
from b45_policy import predict,timing
from b45_score import block,sign_p


def brute(a,b,c,d,v,w,dt,step):
    """Absolute assignments relative to ingress, no transition factorization."""
    p = tables(len(a))[0]
    i,j,k = np.array(list(product(range(len(p)),repeat=3))).T
    u = (b[p[i]]-a)/dt[0]
    m = (c[p[j]]-b[p[i]])/dt[1]
    r = (d[p[k]]-c[p[j]])/dt[2]
    score = sum(np.square(x-y).sum((1,2))*2/f for x,y,f in [
        (u,v,step+dt[0]),(m,u,dt[0]+dt[1]),(r,m,dt[1]+dt[2]),(w[p[k]],r,dt[2]+step)])
    energy = sum((z*z).sum((1,2)) for z in (u,m,r))
    caps = np.linalg.norm(np.array([u,m,r]),axis=3).max((0,2))
    limits = np.array([caps[k==idx].min() for idx in range(len(p))])
    return p[k[score.argmin()]].argsort(),p[k[energy.argmin()]].argsort(),limits


def identity_path(a,times,mode):
    """Independent construction in identity order across both switches."""
    dx,x,h,v,p,_,c1,c2,tau,alpha,feint,edge,s1,s2 = a
    slots = x+dx*np.arange(-1,2)
    perm = np.arange(3)
    xy = np.zeros((*times.shape,3,2))
    xy[...,0] = slots
    xy[...,1] = v*(times[...,None]-.7-p)
    for k,(i,c,s) in enumerate([(int(edge),c1,s1),(1-int(edge),c2,s2)]):
        u = ((times-c)/tau+.5).clip(0,1)
        g = 16*(u*(1-u))**2
        active = mode>>k&1
        progress = ((1-alpha)*(10*u**3-15*u**4+6*u**5)+alpha*(3*u**2-2*u**3)
                    if active else feint*g/2)
        for old,new,sgn in [(i,i+1,1),(i+1,i,-1)]:
            ident = perm[old]
            pos = xy[...,ident,0]
            pos[:] = np.where(u==0,pos,np.where(u==1,slots[new] if active else slots[old],
                                                 slots[old]+sgn*dx*progress))
            if active:
                xy[...,ident,1] += sgn*s*h*g
        if active:
            perm[[i,i+1]] = perm[[i+1,i]]
    return xy,perm


class TestMethods(unittest.TestCase):
    def test_switch_injection(self):
        for n in range(2,8):
            for edges in permutations(range(n-1)):
                inventory = set()
                for bits in product(range(2),repeat=n-1):
                    p = list(range(n))
                    for edge,bit in zip(edges,bits):
                        if bit:
                            p[edge],p[edge+1] = p[edge+1],p[edge]
                    inventory.add(tuple(p))
                    for edge,bit in zip(edges,bits):
                        self.assertEqual(max(p[:edge+1])>edge,bool(bit))
                self.assertEqual(len(inventory),2**(n-1))
        # Repeating a cut breaks injectivity.
        self.assertEqual(len({a^b for a,b in product(range(2),repeat=2)}),2)

    def test_physics_and_integral(self):
        envelope()
        caps = integrated_cap()
        self.assertLess(caps.max(),.92)
        self.assertGreater(caps.max(),.90)
        rng = np.random.default_rng(4590)
        from b45_grid import GRID
        for j in range(0,len(PAIRS),4):
            q = np.linspace(-.23,.23,10001,endpoint=False)+.23/10001
            v = rng.uniform(.6,.64)
            centers = .7+q[:,None]+np.array([-.14,.14])/v
            hit = abs(centers[:,:,None]-GRID[PAIRS[j]])<(.365+.046)/2
            self.assertLessEqual((2.**(hit.any(2).sum(1)-2)).mean(),caps[j]+.00025)

    def test_factorization(self):
        rng = np.random.default_rng(4591)
        for n in (2,3,4):
            for _ in range(8):
                data = rng.normal(size=(6,n,3))
                times = rng.uniform(.08,.66,3)
                dp,speed,b = brute(*data,times,.09)
                got = solve(*data[:,None],times[None],.09,True)
                np.testing.assert_array_equal(dp,got['dp'][0])
                np.testing.assert_array_equal(speed,got['speed'][0])
                self.assertAlmostEqual(got['lower'][0],b.min())
                if got['upper'][0]>b.min():
                    self.assertAlmostEqual(got['upper'][0],np.sort(b)[1])
                    np.testing.assert_array_equal(got['bottle'][0],tables(n)[0][b.argmin()].argsort())
                else:
                    self.assertAlmostEqual(np.sort(b)[1],b.min())

    def test_blind_order(self):
        rng = np.random.default_rng(4592)
        x = rng.normal(size=(3,60,5,3))
        a,ids = anonymize(x,rng)
        b,_ = anonymize(x[:,:,::-1],rng)
        np.testing.assert_array_equal(a,b)
        u,p1 = infer(a,48)
        v,p2 = infer(b,48)
        np.testing.assert_array_equal(p1,p2)
        for k in u:
            np.testing.assert_array_equal(u[k],v[k])
        np.testing.assert_array_equal(np.take_along_axis(x,ids[...,None],axis=2),a)
        # Straight, well separated tracks.
        series = np.arange(5)[None,:,None,None]+100*np.arange(5)[None,None,:,None]
        v = velocity(series[:,::-1],-1.)
        np.testing.assert_allclose(v,1.)
        np.testing.assert_array_equal(approach(a[:,:5],48),p1)

    def test_sign(self):
        for d in [np.array([0,-3,2,-1,-6,2]),np.array([0,0]),np.array([1,1,1,1,1])]:
            vals = np.array(list(product([-1,1],repeat=len(d))))@d
            self.assertAlmostEqual(sign_p(d),float((abs(vals)>=abs(d.sum())).mean()))

    def test_replay(self):
        lock = design()
        for seed in lock['train_seed'][0,:3]:
            seed = int(seed)
            row = carrier(seed,'train',lock['hom'])
            times = TIMES[:,None]+row['width'][:,None]*np.array([-.5,0,.5])
            for mode in range(4):
                xyz,perm = identity_path(row['motion'],times,mode)
                np.testing.assert_array_equal(perm,P[row['truth'][mode]])
                pixels = render(seed,xyz,np.arange(len(times)),row['drift'],
                                row['hom'],row['poly'][:row['vertices']])
                np.testing.assert_array_equal(pixels,row['frames'][row['select'][mode]])

    def test_design(self):
        lock = design()
        names = ('train','cal','A','B','C')
        seeds = np.concatenate([lock[k+'_seed'].ravel() for k in names])
        self.assertEqual(len(np.unique(seeds)),len(seeds))
        for d in names:
            np.testing.assert_array_equal(lock[d+'_keep'].sum(1),18)
        for k in ('seed','keep'):
            np.testing.assert_array_equal(lock['C_'+k],lock['D_'+k])
        with np.load(ROOT/'design.npz') as data:
            for k in lock:
                np.testing.assert_array_equal(data[k],lock[k])

    def test_single_row(self):
        with np.load(ROOT/'weights.npz') as weights, np.load(file('train',0)) as f:
            cfg = dict(weights)
            result = block(f,cfg)
            choices = f['select']
            centers = f['restored']
            for i in range(6):
                for m in range(4):
                    x = centers[choices[i,m]]
                    for k,act in timing(x[None,:5],cfg).items():
                        self.assertEqual(act[0],result[k][i])
                        for draw in range(2):
                            ix = int(act[0])
                            rows = np.r_[np.arange(10),10+13*draw+PAIRS[ix]]
                            pred = predict(x[None,rows],act,[float(cfg['ratio'])])
                            for rule,r in pred.items():
                                name = 'dp' if rule.startswith('dp_') else rule
                                self.assertEqual(r[0],result[name][i,m,draw,ix])


if __name__=='__main__':
    unittest.main()
