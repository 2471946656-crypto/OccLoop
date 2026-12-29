"""Physics and nuisance-removal tests independent of held-out groups."""
import unittest
import numpy as np
from b4515m_camera import FILTER,COLOR,TAPS,config,ideal,expose
from b4515m_edge import registration_term,project


class TestBayer(unittest.TestCase):
    def test_filters(self):
        np.testing.assert_array_equal(FILTER[0,:2,:2],[[0,1],[1,2]])
        np.testing.assert_array_equal(FILTER[1,:2,:2],[[1,0],[2,1]])
        np.testing.assert_array_equal(COLOR[0],-COLOR[1])
        self.assertEqual(int(COLOR.sum()),0)
        for j in [0,1]:
            np.testing.assert_array_equal(np.bincount(FILTER[j].ravel()),[4800,9600,4800])

    def test_equal_dose(self):
        g=config(12)
        np.testing.assert_array_equal(config(12),g)
        for d,e,_,_,x,y in g:
            a=(1-d)*(1-2*e)
            self.assertTrue(.04<=np.hypot(x,y)<=.12)
            for p in [-1,1]:
                for j in [-1,1]:
                    w=(40+9*j*p*a*TAPS)/360
                    self.assertGreater(w.min(),0)
                    self.assertAlmostEqual(w.sum(),1.)
                    self.assertAlmostEqual(w@TAPS/8,.1875*j*p*a)

    def scene(self,speed):
        h=np.tile(np.array([[64.,0.,80.],[0.,61.,60.],[0.,0.,1.]]),(2,1,1))
        phase=TAPS/8*.022*speed
        v=.091*np.stack([np.cos(phase),np.sin(phase)],1)
        xy=np.stack([v,-v],1)[None]
        return h,xy

    def test_static_equal_intensity(self):
        h,xy=self.scene(0.)
        for setting in (config(19),ideal()):
            a=expose(112,h,1,xy,setting)
            self.assertTrue(a.any())
            np.testing.assert_array_equal(a[0],a[1])
            np.testing.assert_array_equal(a[1],a[2])
            np.testing.assert_array_equal(a,expose(112,h,-1,xy,setting))

    def test_continuous_reversal(self):
        h,xy=self.scene(.95)
        a=expose(110,h,1,xy,config(19))
        b=expose(110,h,-1,xy[:,::-1],config(19))
        np.testing.assert_array_equal(a,b)
        self.assertGreater((a[0]!=a[2]).sum(),0)
        self.assertGreater((a[1]!=a[2]).sum(),0)

    def test_additive_color_field(self):
        h,xy=self.scene(.79)
        param=config(11)
        field=np.zeros((2,2,120,160))
        out=expose(124,h,1,xy,param)
        np.testing.assert_array_equal(out,expose(124,h,1,xy,param,field=field))
        adj=param.copy()
        adj[:,4:]=0.
        field+=param[:,4:,None,None]
        np.testing.assert_array_equal(out,expose(124,h,1,xy,adj,field=field))
        with self.assertRaises(ValueError):
            expose(124,h,1,xy,param,field=field[0])

    def test_flatten_time(self):
        h,xy=self.scene(.97)
        g=config(2)
        for i,v in [(0,1.),(1,.5)]:
            sample=g.copy()
            sample[:,i]=v
            out=expose(99,h,-1,xy,sample)
            np.testing.assert_array_equal(out[0],out[2])


class TestJoint(unittest.TestCase):
    def test_jacobian(self):
        h=np.array([[[[89.,2.,75.],[3.,-84.,57.],[.01,.14,1.]],
                     [[76.,-2.,82.],[.2,79.,48.],[-.14,-.083,1.]]]])
        rng=np.random.default_rng(187)
        xy=rng.uniform(-.2,.2,(1,2,2,7,2))
        grad=registration_term(h,xy)
        for j in [0,1]:
            for i in [0,1]:
                for k in range(7):
                    q=xy[0,j,i,k]
                    pix=h[0,j]@np.r_[q,1]
                    pix/=pix[2]
                    for col in [0,1]:
                        step=np.eye(3)[col]*1.e-4
                        def drop(raw):
                            center=np.linalg.solve(h[0,j],raw)
                            return center[:2]/center[-1]
                        obs=(drop(pix+step)-drop(pix-step))/2.e-4
                        np.testing.assert_allclose(grad[0,j,i,k,:,col],obs,atol=2.e-10,rtol=0.)

    def test_projection_of_shared_shift(self):
        rng=np.random.default_rng(342)
        shape=(2,2,4,2,2,41)
        z=rng.normal(size=(*shape,3))
        z[...,-1]=1.
        common=rng.normal(size=(*shape,2))
        w=rng.uniform(.3,.9,size=shape)
        q=rng.normal(size=shape)
        nuisance=(z*rng.normal(size=(*shape[:-1],1,3))).sum(-1)
        shared=(common*rng.normal(size=(*shape[:-2],1,1,2))).sum(-1)
        r=q+nuisance+shared
        y=project(z,common,q,r,w)
        np.testing.assert_allclose(y[...,0],y[...,1],rtol=0,atol=5.e-8)
        # The same displacement with opposite effects on the two disks must survive.
        shared[...,0,:]*=-1
        alt=project(z,common,q,q+shared,w)
        self.assertGreater(abs(alt[...,0]-alt[...,1]).max(),.05)


class TestStudy(unittest.TestCase):
    def test_clock_budgets(self):
        import b4515m_spec as s
        self.assertEqual(len(s.TESTS),130)
        self.assertEqual(len(s.CONDITIONS),48)
        self.assertEqual(s.PHYSICAL,144)
        self.assertEqual(len({tuple(x) for x in s.SELECT}),3)
        for seq in s.SELECT:
            self.assertEqual(len(set(seq)),9)
            self.assertEqual(list(seq[:5]),list(range(5)))
            self.assertEqual(int(seq[-1]),8)
            self.assertTrue((np.diff(s.ALL[seq])>0).all())
        for i,x in enumerate(s.TESTS):
            self.assertEqual(x[1],['FD','T'][i%2])
            for f,a,h,k in (x[3:7],x[7:]):
                self.assertIn(f,s.TYPES)
                if a=='U':
                    self.assertEqual(h,s.MAIN)
                    self.assertEqual(x[2],'timing')
                else:
                    self.assertIn(h,s.CHOICES[a])
                if x[2]=='identity':
                    self.assertIn(k,s.METHODS)
                else:
                    self.assertEqual(k,'')

    def test_pressure_matching(self):
        from b4515m_field import field,strengths
        slope=strengths(12)
        a,b=[field(kind,slope) for kind in 'RT']
        self.assertIsNone(field('G',slope))
        self.assertTrue(((abs(slope)>=.0015)&(abs(slope)<=.0035)).all())
        np.testing.assert_array_equal((a*b).sum(1),0)
        np.testing.assert_array_equal((a*a).sum(1),(b*b).sum(1))
        with self.assertRaises(ValueError):
            field('T',np.array([-.01,.008]))

    def test_group_bound(self):
        from b4515m_score import upper
        self.assertLess(upper(0,864),.01)
        self.assertGreater(upper(1,864),.01)
        self.assertAlmostEqual((1-upper(0,864))**864,.05/144,places=12)

    def test_estimators_input(self):
        import b4515m_bank as b
        with self.assertRaises(ValueError):
            b.schedule(np.zeros((1,6,2,120,160)),{},'L',None,None)
        with self.assertRaises(ValueError):
            b.predict(dict(seed=0),'L',None,None)
        with self.assertRaises(ValueError):
            b.camera({},'J','G','extra')

    def test_probe(self):
        # Separate non-evaluation synthetic ID. Check decisions without accessing any identity labels.
        import b4515m_bank as b
        import b4515m_spec as s
        from b4515m_field import strengths
        from b4515h_score import image_rows
        g=b.design()
        sid=451636
        self.assertNotIn(sid,g['seed'])
        sample=dict(hom=g['hom'],seed=np.array([sid]),beta=np.array([-.005]),keep=np.array([True]),
                    radiometry=config(sid)[None],slope=strengths(sid)[None])
        demo=b.render(sample,slice(None),'D')
        locked=b.calibrated()
        sensor=b.params()
        for state in 'CJ':
            for kind in 'GRT':
                base=None
                for arm in 'WLU':
                    camera=b.camera(demo,state,kind,arm)
                    frame=image_rows(camera)
                    if base is None:
                        base=frame
                    else:
                        np.testing.assert_array_equal(frame[:,:,np.arange(11)!=4],base[:,:,np.arange(11)!=4])
                    np.testing.assert_array_equal(frame[:,0,:5],frame[:,1,:5])
                self.assertGreater((base[:,:,4]!=frame[:,:,4]).sum(),0)
        for arm in 'WLU':
            v=b.camera(demo,'J','T',arm)
            x,meta=b.extract(v)
            margin,gain,fixed=b.schedule(x,meta,arm,locked,sensor[2][0]['meter'])
            # Withhold all future frames and invalidate the second counterfactual copy.
            probe={k:a.copy() for k,a in v.items()}
            eligible=np.zeros(probe['counts'].shape,bool)
            eligible[:,0,:5]=True
            support=np.repeat(eligible.ravel(),probe['counts'].ravel())
            probe['pixels'][~support]=0
            probe['width'][:,5:]=0.
            probe['polarity'][:,5:]=0
            clipped,spec=b.extract(probe)
            np.testing.assert_array_equal(clipped,x)
            for k in meta:
                np.testing.assert_array_equal(spec[k],meta[k])
            response=b.predict(v,arm,sensor,locked)
            if arm=='U':
                np.testing.assert_array_equal(response['flat_margin'],margin)
                continue
            np.testing.assert_array_equal(response['channel_gain'],gain)
            np.testing.assert_array_equal(response['margins'],margin)
            np.testing.assert_array_equal(response['choices'][0,:3],[0,1,2])
            np.testing.assert_array_equal(response['choices'][:,3:],1+(margin>=0))
            self.assertEqual(response['policies'].shape,(1,3,2,len(s.METHODS),2))
            self.assertEqual(fixed.shape,(1,2,120,160))

    def test_scoring_directions(self):
        import b4515m_score as assess
        for k in [-1,0,1]:
            r=assess.compare(np.full(864,k,dtype=int),8,0)
            self.assertEqual(r['passed'],k==1)
            self.assertEqual(r['worse'],k==-1)
            self.assertEqual(r['gain_points'],12.5*k)
        a=np.zeros(864,dtype='i1')
        a[:200]=1
        a[200:400]=-2
        self.assertFalse(assess.compare(a,8,0)['worse'])

    def test_corners(self):
        import b4515m_score as score
        n=score.N
        def make(arm,target,h):
            truth=np.broadcast_to([0,1],(n,3,2))
            options=np.zeros((n,3,2,len(score.METHODS),2),'i1')
            options[:,target]=truth[:,target,:,None,None]
            return dict(truth=truth,policies=options,
                        choices=np.full((n,len(score.CHOICES[arm])-1),h,'i1'))
        mask=np.arange(n)%10!=0
        result=score.corners(make('W',2,1),make('L',1,2),mask)
        self.assertEqual(result['all'],[960,0,0,960])
        self.assertEqual(result['release'],[864,0,0,864])


if __name__=='__main__':
    unittest.main()
