"""Prerelease analytical and camera fixtures for B45.15g, outside the scored IDs."""
from functools import lru_cache
import unittest
import numpy as np
from b4515_grid import masks,models
from b4515c_potential import FIELDS
from b4515e_fit import read_pair,previous
from b4515g_bank import checked,capture,predict,LAWS
from b4515g_policy import (METHODS,BASE,ARMS,PARENTS,TIMES,signs,reachable,support,options)
from b4515g_score import (upper,records,summarize,per_law,complete,compare,test as paired)


@lru_cache(None)
def fixture(law):
    j=LAWS.index(law)
    frame=capture(9979701+j,law,-1 if j<2 else j%4,checked()['hom'])
    raw={k:v if k in ('index','pixels') else np.asarray(v)[None] for k,v in frame.items() if k in FIELDS}
    d=predict(raw,masks(law),(read_pair(),previous(),models()))
    truth=np.zeros_like(d['address'],dtype=int)
    truth[:,:,1:]=1
    bit=(masks(law)[None,:,None]>>d['address'])&1
    y=dict(truth=truth,reply=bit,decisions=np.take_along_axis(
        d['policies'],np.arange(2)^bit[...,None,None],axis=-1),
        keep=np.ones(1,bool),bad_input=np.zeros_like(truth,bool),true_paths=np.zeros_like(d['cuts'],bool),
        intended=np.zeros_like(d['cuts'],bool),max_error=np.zeros_like(truth,float))
    return d,y


class TurnCount(unittest.TestCase):
    def test_known_minimum(self):
        self.assertEqual([len(signs(7,n)) for n in (0,1,2)],[2,12,30])
        a=np.array([[0,1,2,3,4,5,6,7],[0,1,2,3,4,3,2,1],[0,1,2,1,0,1,2,3],
                    [0,1,2,1,0,1,2,1],[0,1,2,1,0,1,0,1],[0,1,3,4,4,4,4,4],
                    [0,0,0,0,0,0,0,0]],float)
        for direction in [1,-1]:
            result=support(direction*a,np.zeros_like(a),np.arange(8))
            self.assertEqual(result.tolist(),[31,30,28,24,8,16,31])

    def test_global_intersection(self):
        # Every adjacent pair has a feasible step, but the whole path cannot move 4 in 2 seconds.
        a=np.array([[0.,2.,4.],[0.,2.,3.4]])
        e=np.array([[0.,1.,0.],[0.,1.,0.]])
        ok=reachable(a,e,np.array([0,1,2]),np.ones((1,2)))
        self.assertEqual(ok.tolist(),[False,True])
        with self.assertRaises(ValueError):
            reachable(a,e[:,:1],np.arange(3),np.ones((1,2)))

    def test_variable_rate_with_unknown_turn(self):
        # These arcs reverse at a uniformly random time between sampled observations.
        g=np.random.default_rng(9979712)
        t=np.delete(TIMES,6)
        tau=g.uniform(-1,2,(600,1))
        left,right=g.uniform(.1,1.70,(2,600,1))
        arc=left*np.minimum(t,tau)-right*np.maximum(t-tau,0.)
        e=g.uniform(.01,.25,arc.shape)
        observed=arc+g.uniform(-1,1,arc.shape)*e
        result=support(observed,e,t)
        self.assertTrue(((result&2)>0).all())
        np.testing.assert_array_equal(result,support(3.4-observed,e,t))

    def test_masking_and_exit_swap(self):
        z=np.stack([np.cos(TIMES),np.sin(TIMES)],axis=1)*.094
        center=np.stack([z,-z],axis=1)[None]
        cuts=np.ones((1,24),int)
        cuts[:,[0,1]]=0
        ok=np.ones(1,bool)
        a,v=options(center,cuts,ok,np.array([0]))
        self.assertEqual(a[0,0],31)
        self.assertEqual(v[0,1],0)
        self.assertEqual(v[0,5],0)
        self.assertEqual(options(center,cuts,ok,np.array([1]))[1][0,5],-1)
        center[:,8]=center[:,8,::-1]
        p,q=options(center,cuts[:,np.arange(24)^1],ok,np.array([1]))
        np.testing.assert_array_equal(a,p[:,np.arange(24)^1])
        np.testing.assert_array_equal(q,np.where(v<0,v,1-v))
        self.assertTrue((options(center,cuts,~ok,np.array([1]))[1]==-1).all())
        cuts[:,:]=1
        cuts[:,1]=0
        self.assertTrue((options(center,cuts,ok,np.array([1]))[1]==-1).all())

    def test_new_family(self):
        for k in range(4):
            x=capture(9979720+k,'W',k,checked()['hom'])
            r,_,v,sign,turn,back,w,*rest=x['parameters']
            self.assertTrue(.09<=r<=.105 and .136<=v<=.15)
            self.assertTrue(.1<=turn<=.7 and 1.<=back<=1.70 and w==.04)
            self.assertTrue(x['envelope'][0]<=.16 and x['envelope'][3]<=1.7)
            self.assertEqual(np.count_nonzero(x['rotation']),int(k!=0))
            self.assertAlmostEqual(x['target'][0,0],sign*v/r)
            self.assertAlmostEqual(x['target'][0,8],sign*v/r)
            self.assertLess(x['target'][0,5]*sign,0)
            self.assertEqual(x['counts'].shape,(2,1,9,2))

    def test_cohorts_and_tables(self):
        g=checked()
        ids=np.concatenate([g[k+'_seed'] for k in LAWS])
        self.assertEqual(len(np.unique(ids)),6400)
        self.assertFalse(np.isin(np.arange(9979700,9979730),ids).any())
        self.assertEqual(len(set(METHODS)),111)
        for k in LAWS:
            d,y=fixture(k)
            self.assertTrue(np.isin(y['decisions'],[0,1]).all())
            np.testing.assert_array_equal(d['policies'][...,48:,:],d['strategies'])
            for j,a in enumerate(ARMS):
                issue=d['replies'][...,j,None]
                for p in PARENTS:
                    expect=np.where(issue>=0,issue,d['strategies'][...,BASE.index(p),:])
                    np.testing.assert_array_equal(d['policies'][...,METHODS.index(a+'_'+p),:],expect)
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
        e[:,1:,:,METHODS.index('one_pair'),0]=False
        e[:,1:,:,METHODS.index('one_pair'),1]=True
        z=paired({'L':dict(error=e,w=np.zeros(e.shape[:3],int))},'L1','one_pair','pair',0)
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
