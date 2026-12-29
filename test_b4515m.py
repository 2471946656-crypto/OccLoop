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


if __name__=='__main__':
    unittest.main()
