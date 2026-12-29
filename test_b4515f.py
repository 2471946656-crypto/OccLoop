"""Purpose-built fixtures for B45.15f, disjoint from every scored release."""
from functools import lru_cache
import unittest
import numpy as np
from b4515_grid import masks,models,TIMES
from b4515_bank import capture
from b4515c_potential import FIELDS
from b4515e_fit import read_pair, previous
from b4515f_policy import METHODS,OLD,PARENTS,ARMS,interval,advice,coordinates,intervene
from b4515f_bank import LAWS,predict,checked
from b4515f_score import upper,records,summarize,per_law,complete,compare,test as paired


def example(t,rate=1.69):
    angle=2.85+rate*t
    z=.094*np.stack([np.cos(angle),np.sin(angle)],axis=1)
    centers=np.stack([z,-z],axis=1)[None]
    cuts=np.ones((1,24),int)
    cuts[:,[0,1,8,9,16,17]]=0
    return centers,cuts


@lru_cache(None)
def fixture(law):
    j=LAWS.index(law)
    frame=capture(9979601+j,law,-1 if j<2 else j%4,checked()['hom'])
    raw={k:v if k in ('index','pixels') else np.asarray(v)[None] for k,v in frame.items() if k in FIELDS}
    d=predict(raw,masks(law),(read_pair(),previous(),models()))
    truth=np.zeros_like(d['address'],dtype=int)
    truth[:,:,1:]=1
    bit=(masks(law)[None,:,None]>>d['address'])&1
    y=dict(truth=truth,reply=bit,decisions=np.take_along_axis(
        d['strategies'],np.arange(2)^bit[...,None,None],axis=-1),
        keep=np.ones(1,bool),bad_input=np.zeros_like(truth,bool),
        true_paths=np.zeros_like(d['cuts'],bool),max_error=np.zeros_like(truth,float))
    return d,y


class SpeedTests(unittest.TestCase):
    def test_intervals(self):
        t=np.array([0.,-1.,-1.])
        a=np.array([[1.,2.,2.],[1.,2.,2.19],[1.,2.,2.21],[1.,4.,4.]])
        lo,hi,ok=interval(a,np.full_like(a,.1),t)
        np.testing.assert_allclose([lo[0],hi[0],hi[1]],[-1.2,-.8,-.99])
        self.assertEqual(ok.tolist(),[True,True,False,False])
        _,_,ok=interval(a[:1],np.ones_like(a[:1]),np.zeros_like(t))
        self.assertTrue(ok[0])

    def test_wrap_and_reverse(self):
        for speed in (1.69,-1.69):
            for t,expected in [(TIMES,[0,-1,0,0]),(-abs(TIMES),[-1,0,0,0])]:
                x,c=example(t,speed)
                r=advice(x,c)
                self.assertTrue(r['safe'][0] and r['moving'][0])
                self.assertEqual(r['advice'][0].tolist(),expected)
                x[:,[0,3,8]]=x[:,[0,3,8],::-1]
                changed=advice(x,c[:,np.arange(24)^1])
                self.assertEqual(changed['advice'][0].tolist(),[-1 if k<0 else 1-k for k in expected])
                np.testing.assert_array_equal(changed['support'][:,np.arange(24)^1],r['support'])

    def test_veto(self):
        x,c=example(TIMES,0.)
        r=advice(x,c)
        self.assertFalse(r['moving'][0])
        self.assertEqual(r['advice'][0].tolist(),[-1,-1,-1,0])
        for k in (0,8):
            z=x.copy()
            z[:,k]=0
            r=advice(z,c)
            self.assertFalse(r['safe'][0])
            self.assertFalse(r['support'].any())
            self.assertTrue((r['advice']<0).all())
        self.assertFalse(coordinates(np.ones((1,2,2)),np.array([0,2]))[-1][0])
        with self.assertRaises(ValueError):
            advice(x*np.nan,c)

    def test_singleton(self):
        x,c=example(TIMES)
        c[:,1::2]=1
        r=intervene(x,c,np.zeros((1,len(OLD),2),int))
        self.assertTrue((r['advice']<0).all())
        self.assertFalse(r['strategies'].any())

    def test_conditional_tables(self):
        g=checked()
        ids=np.concatenate([g[k+'_seed'] for k in LAWS])
        self.assertEqual(len(np.unique(ids)),5760)
        self.assertFalse(np.isin(np.arange(9979600,9979620),ids).any())
        self.assertEqual(len(set(METHODS)),63)
        for k in LAWS:
            d,y=fixture(k)
            self.assertTrue(np.isin(y['decisions'],[0,1]).all())
            np.testing.assert_array_equal(d['strategies'][...,32:,:],d['table'])
            for j,a in enumerate(ARMS):
                issue=d['advice'][...,j,None]
                for p in PARENTS:
                    expect=np.where(issue>=0,issue,d['table'][...,OLD.index(p),:])
                    np.testing.assert_array_equal(d['strategies'][...,METHODS.index(a+'_'+p),:],expect)
            self.assertTrue((g[k+'_keep'].reshape(-1,20).sum(1)==18).all())

    def test_synthetic_accounting(self):
        held={}
        by_law={}
        for k in LAWS:
            d,y=fixture(k)
            held[k]=row=records(d,y,masks(k))
            by_law[k]=per_law(d,y,masks(k),row)
            s=summarize([row])
            self.assertEqual(s['mass'],72)
            for a in ARMS:
                for p in PARENTS:
                    z=s['methods'][a+'_'+p]
                    self.assertEqual(z['units20']+z['fixed20']-z['harmed20'],s['methods'][p]['units20'])
                    self.assertAlmostEqual(z['percent'][2],z['units20']*5/72)
        self.assertFalse(complete(by_law,held,held)['replace'])

    def test_statistical_unit(self):
        e=np.zeros((16,5,1,len(METHODS),2),bool)
        e[:,1:,:,:,0]=True
        e[:,1:,:,METHODS.index('either_pair'),0]=False
        e[:,1:,:,METHODS.index('either_pair'),1]=True
        z=paired({'L':dict(error=e,w=np.zeros(e.shape[:3],int))},'L1','either_pair','pair',0)
        self.assertEqual((z['wins'],z['losses'],z['mass']),(16,0,64))
        self.assertEqual(z['ci_points'],[90.,90.])
        self.assertTrue(z['passed'])
        self.assertLess(upper(0,576),.01)
        self.assertGreater(upper(1,576),.01)
        table=dict(mass=100,methods={'a':dict(units20=2),'b':dict(units20=0)})
        self.assertTrue(compare('L',1,table,'a','b')['passed'])
        table['methods']['a']['units20']=3
        self.assertFalse(compare('L',1,table,'a','b')['passed'])


if __name__=='__main__':
    unittest.main()
