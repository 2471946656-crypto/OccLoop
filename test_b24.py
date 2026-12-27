import unittest
import json
import numpy as np
import torch
from b24_eval import choices,load,decide,quota,TEST,N,R,B,ROOT
from b24_train import ranking
from b23_model import Value


class Audit(unittest.TestCase):
    def test_order(self):
        self.assertEqual(sum(p.numel() for p in Value().parameters()),2597)
        z = torch.zeros(1,4,4)
        z[0,0,1] = 2
        y = torch.tensor([[1,0,1,0]])
        valid = torch.tensor([[True,True,False,False]])
        self.assertLess(ranking(z,y,valid),ranking(z.flip(2),y,valid))
        self.assertEqual(ranking(z,y,~valid&valid),0)

    def test_future(self):
        d = load(TEST[0],0)
        first = list(choices(d))
        for k in ('out','extra','y','twins','rule','rank'):
            del d[k]
        d['pre'][:,1] = torch.nan
        d['action'][:,1] = -1
        for a,b in zip(first,choices(d)):
            np.testing.assert_array_equal(a[1],b[1])
            if a[2] is not None:
                np.testing.assert_array_equal(a[2],b[2])

    def test_images(self):
        for s in TEST:
            with np.load(ROOT/f'patch{s}_0.npz') as f:
                x = f['patch']
                self.assertEqual(f['twins'].sum(),N//5)
                for r in range(1,R):
                    with np.load(ROOT/f'patch{s}_{r}.npz') as v:
                        for k in ('env','perm','twins','quads','eye'):
                            np.testing.assert_array_equal(f[k],v[k])
                        z = v['patch']
                        np.testing.assert_array_equal(x[:,:3],z[:,:3])
                        self.assertTrue((x[:,3:]!=z[:,3:]).reshape(N,4,-1).any(-1).all())

    def test_decisions(self):
        cuts = json.loads((ROOT/'anchors.json').read_text())
        for s in TEST:
            log = np.genfromtxt(ROOT/f'{s}.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
            self.assertEqual(len(log),11*N*R)
            plans = list(choices(load(s,0)))
            for r in range(R):
                d = load(s,r)
                for k,a,_,_ in plans:
                    rows = log[(log['method']==k)&(log['repeat']==r)]
                    np.testing.assert_array_equal(rows['scene'],s+np.arange(N))
                    np.testing.assert_array_equal(rows['action'],a.numpy())
                    np.testing.assert_array_equal(rows['truth'],d['y'].numpy())
                    g,c,keep = decide(d,k,a)
                    accept,_ = quota(c,cuts[k])
                    np.testing.assert_array_equal(rows['release'],accept)
                    self.assertTrue((accept.reshape(-1,B).sum(1)==B//2).all())
                    np.testing.assert_array_equal(rows['guess'],g)
                    np.testing.assert_array_equal(g,np.where(keep,rows['pre'],rows['raw']))
