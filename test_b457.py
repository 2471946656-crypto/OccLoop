import unittest
from itertools import product
from functools import lru_cache
import numpy as np

from b457_grid import design,P,STAMP,POLICY,ROOT
from b457_policy import dp,predict
from b457_score import index,compare


@lru_cache(maxsize=3)
def assignments(length):
    # Each row maps entrance IDs to detected slots at each observation.
    codes = np.array(list(product(range(6),repeat=length-1)))
    orders = np.column_stack([np.zeros(len(codes),int),codes])
    exit_id = (P[orders[:,-1]].argsort(1)[:,None,:]==P).all(2).argmax(1)
    return P[orders],exit_id


def exhaustive(x,t,penalty):
    order,target = assignments(len(t))
    a = x[np.arange(len(t))[None,:,None],order]
    gap = np.diff(t)
    segment = np.diff(a,axis=1)
    v = segment/gap[None,:,None,None]
    energy = (np.square(segment).sum((2,3))/gap).sum(1)
    accel = np.square(np.diff(v,axis=1)).sum((2,3))
    energy += penalty*(accel/(.5*(gap[1:]+gap[:-1]))).sum(1)
    return np.array([energy[target==code].min() for code in range(6)])


class Tests(unittest.TestCase):
    def test_dp_vs_exhaustive(self):
        rng = np.random.default_rng(45720)
        for m in [3,4,5]:
            t = np.cumsum(rng.uniform(.05,.6,m))
            x = rng.normal(size=(12,m,3,2))
            for weight in [0.,.04]:
                expected = np.array([exhaustive(a,t,weight) for a in x])
                np.testing.assert_allclose(dp(x,t,weight),expected,atol=1.e-10)

    def test_grid(self):
        fresh = design()
        with np.load(ROOT/'design.npz') as frozen:
            for k,v in fresh.items():
                np.testing.assert_array_equal(v,frozen[k])
        self.assertEqual(fresh['sharp'].tolist(),[0,8,9,10,18])
        self.assertEqual(len(fresh['half']),8)
        self.assertEqual(len(fresh['endpoint']),7)
        seeds = []
        for n in ['X','R','I']:
            seeds.extend(fresh[n+'_seed'].ravel())
            self.assertTrue((fresh[n+'_keep'].sum(1)==18).all())
        self.assertEqual(len(set(seeds)),720)
        np.testing.assert_array_equal(fresh['R_seed'],fresh['G_seed'])

    def test_faults(self):
        for policy in POLICY:
            slots,idx = index('X',policy,'two')
            self.assertEqual(slots[:,1:-1].tolist(),[[0,1],[0,1]])
            for name in ['R','I','G']:
                for event in ['ghost','spin']:
                    s,i = index(name,policy,event)
                    self.assertEqual(i[[0,-1]].tolist(),[0,6])
                    self.assertTrue((s[:,[0,-1]]==0).all())
                    self.assertTrue(np.array_equal(s[:,1:-1]!=0,np.eye(3,dtype=bool)))

    def test_slot_order(self):
        x = np.array([[0.,0.],[1.,0.],[0.,1.]])
        rng = np.random.default_rng(45721)
        order = rng.integers(0,6,size=(18,5))
        z = x[P[order]]
        y = np.take_along_axis(P[order[:,0]].argsort(1),P[order[:,-1]],axis=1)
        target = (P==y[:,None]).all(2).argmax(1)
        pred,_,_ = predict(z,STAMP[POLICY['planned']])
        self.assertTrue((target[:,None]==pred).all())

    def test_sign(self):
        y = np.zeros((10,3),int)
        pred = np.zeros((10,3,6),int)
        pred[:8,0,3] = 1
        pred[8,0,4] = 2
        pred[9,1,4] = -1
        row = compare(dict(label=y,pred=pred),np.ones(10,bool))
        self.assertEqual(row['saved'],8)
        self.assertEqual(row['harmed'],2)
        self.assertAlmostEqual(row['p'],112/1024)


if __name__=='__main__':
    unittest.main()
