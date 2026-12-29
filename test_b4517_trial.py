"""B45.17 tests use old development seeds. No sample from the new bank is scored."""
import unittest
from collections import Counter
import numpy as np
from b4517_develop import raw_block
from b4517_bank import (camera,history,calibrated,predict,render,config,strengths,PREVIOUS,params,
                        schedule,extract,PIXELS,STATES,TYPES,CHOICES,FIT,load,CAL,SHARD)
from b4517_spec import CLOCKS,DP,MAIN,ROUTE,ACTIVE,TARGET,TESTS,PHYSICAL,CONDITIONS
import b4517_score as scoring
same=np.testing.assert_array_equal


def development(n):
    seed=raw_block(0)['seed'][:n]
    alpha=[np.random.default_rng([451711,int(s)]) for s in seed]
    with np.load(PREVIOUS/'design.npz') as f:
        hom=f['hom']
    return dict(seed=seed,keep=np.arange(n)%2==0,hom=hom,
                lens=np.array([np.random.default_rng([451712,int(s)]).integers(2) for s in seed]),
                beta=np.array([a.choice([-1.,1.])*a.uniform(.004,.008) for a in alpha]),
                radiometry=np.stack([config(s) for s in seed]),
                slope=np.stack([strengths(s) for s in seed]))


class Design(unittest.TestCase):
    def test_comparisons(self):
        self.assertEqual(len(set(TESTS)),272)
        self.assertEqual(len(set(CONDITIONS)),64)
        self.assertEqual(PHYSICAL,192)
        self.assertEqual(Counter(t[0] for t in TESTS),dict(system=48,memory=64,model=64,
                  classical=16,decoder=16,ordering=8,history=32,clock=24))
        for family,pop,unit,*pair in TESTS:
            for field,a,t,k in (pair[:4],pair[4:]):
                self.assertIn(field,TYPES)
                if a!='U':
                    self.assertIn(t,ACTIVE[a])
                if unit=='identity' and family!='decoder':
                    self.assertEqual(k,DP)
                if unit=='timing':
                    self.assertFalse(k)

    def test_choice(self):
        self.assertEqual(load(CAL)['gate']['advance'],ROUTE)
        self.assertIn(MAIN,ACTIVE['L'])
        self.assertEqual(len(ACTIVE['L']),20)
        self.assertEqual(len(ACTIVE['W']),9)
        self.assertEqual(TARGET,['T','X'] if ROUTE=='paired' else ['T'])

    def test_group_upper(self):
        self.assertLess(scoring.upper(0,864),.01)
        self.assertGreater(scoring.upper(1,864),.01)
        self.assertAlmostEqual((1-scoring.upper(0,864))**864,.05/192)

    def test_units(self):
        x=np.ones(864,dtype=int)
        a=scoring.compare(x,8,0)
        self.assertTrue(a['passed'])
        self.assertEqual(a['gain_points'],12.5)
        self.assertTrue(scoring.compare(-x,4,1)['worse'])
        self.assertFalse(scoring.compare(x*0,4,1)['passed'])


class ImagePair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g=development(2)
        g['lens']=np.array([1,0])
        cls.raw=render(g,slice(0,2),'DT')
        cls.both=params()
        cls.lock=calibrated()

    def sample(self,kind='H',arm='L',state='J'):
        return camera(self.raw,state,kind,arm)

    def test_hybrid(self):
        t,x,h=(history(self.raw,k) for k in ('T','X','H'))
        for i in range(2):
            same(h[i,:,i],t[i,:,i])
            same(h[i,:,1-i],x[i,:,1-i])
        self.assertTrue(np.any(t!=x))

    def test_identical_decision_exposures(self):
        for state in STATES:
            for arm in 'LWU':
                z=[extract(self.sample(c,arm,state))[0] for c in 'TXH']
                same(z[0][:,4],z[1][:,4])
                same(z[2][:,4],z[1][:,4])
                self.assertTrue((z[0][:,:4]!=z[2][:,:4]).any())

    def test_only_prefix(self):
        packet=self.sample()
        self.assertEqual(set(packet),set(PIXELS))
        with self.assertRaises(ValueError):
            predict({**packet,'lens':self.raw['lens']},'L',self.both,self.lock)
        with self.assertRaises(ValueError):
            self.sample(kind='B')
        with self.assertRaises(ValueError):
            self.sample(arm='B')
        x,meta=extract(packet)
        with self.assertRaises(ValueError):
            schedule(x,{**meta,'type':'X'},'L',self.lock,self.both[2][0]['meter'])

    def test_individual(self):
        for arm in 'WL':
            packet=self.sample(arm=arm)
            x,meta=extract(packet)
            l=predict(packet,arm,self.both,self.lock)
            for i in range(len(x)):
                one={k:v[i:i+1] for k,v in meta.items()}
                m,g,b=schedule(x[i:i+1],one,arm,self.lock,self.both[2][0]['meter'])
                self.assertEqual(m.shape,(1,len(ACTIVE[arm])-3))
                self.assertEqual(b.shape,(1,5,2,120,160))
                same(g[0],l['channel_gain'][i])
                np.testing.assert_allclose(m[0],l['margins'][i],rtol=1.e-8,atol=1.e-9)
                same(l['choices'][i,3:],1+(m[0]>=0))

    def test_rejected_routes(self):
        before=self.sample('T','L','C')
        after=self.sample('T','L','J')
        x,_=extract(before)
        y,_=extract(after)
        same(x[:,:4],y[:,:4])
        self.assertTrue((x[:,4]!=y[:,4]).any())
        flip=history(self.raw,'H').copy()
        flip[0]*=0
        self.assertNotEqual(history(self.raw,'H')[0].sum(),0)


if __name__=='__main__':
    unittest.main()
