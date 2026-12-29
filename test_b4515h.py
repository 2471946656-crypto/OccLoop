"""Analytical, isolation and engineering checks. Uses no B45.15h evaluation images."""
from functools import lru_cache
import unittest
import numpy as np
from b4514_packets import references
from b4514_bank import integrate
from b4515h_bank import (capture,stack,params,predict,checked,PIXELS,METHODS,phases,bodies)
from b4515h_spec import (N,LAWS,ALL,SELECT,CONTROLLERS,DELTA,H,RATE)
from b4515h_policy import (time_axis,select_camera,decode,controller,motion,profiles,packets,
                           controls,speed,turns)
from b4515h_score import image_rows,choose,pair_test,summary,upper,TESTS


@lru_cache(None)
def fixture(k):
    grid=checked()
    sample=stack([capture(seed,k,grid['hom']) for seed in [9979801,9979802]])
    camera={name:sample[name] for name in PIXELS}
    return sample,camera,predict(camera,params())


class SameTime(unittest.TestCase):
    def test_limits_and_phase(self):
        t=np.linspace(-1.04,2.04,50001)
        for k in LAWS:
            x,v=phases(t,k,.80,1.05)
            for angle in (x+v,x-v):
                self.assertLessEqual(abs(np.diff(angle)/np.diff(t)).max(),1.70)
            a=0 if k=='E' else 1
            ts=(np.array([a,a+1])[:,None]+np.linspace(-.011,.011,401))
            _,y=phases(ts,k,1.,.8)
            np.testing.assert_allclose(y[0],0,atol=1.e-13)
            np.testing.assert_allclose(y[1],np.pi/2,atol=1.e-13)
        self.assertLess(RATE*.093+.002,.16)

    def test_disjoint(self):
        g=checked()
        self.assertEqual(len(np.unique(g['seed'])),640)
        self.assertFalse(np.isin(np.arange(9979800,9979830),g['seed']).any())
        self.assertEqual(int(g['keep'].sum()),576)
        for schedule in ALL[SELECT]:
            self.assertTrue((np.diff(schedule)>0).all())
        self.assertEqual(len(set(METHODS)),111)
        self.assertEqual(len(set(TESTS)),21)

    def test_time_scope(self):
        clocks=[motion,profiles,packets,speed,turns]
        saved=[a.TIMES for a in clocks]
        with self.assertRaisesRegex(RuntimeError,'fixture'):
            with time_axis(ALL[SELECT[2]]):
                np.testing.assert_array_equal(controls.OBS,[0,.75,1.25,1.625,2])
                for a in clocks:
                    np.testing.assert_array_equal(a.TIMES,ALL[SELECT[2]])
                raise RuntimeError('fixture')
        self.assertTrue(all(a.TIMES is b for a,b in zip(clocks,saved)))
        with self.assertRaises(ValueError):
            with time_axis(ALL[SELECT[1]][::-1]):
                pass

    def test_twin_grid(self):
        for k in LAWS:
            raw,cam,d=fixture(k)
            image=image_rows(cam)
            gap=(image[:,0]!=image[:,1]).any((-1,-2))
            for j,visit in enumerate(SELECT):
                visible=(1 if k=='E' else 2)==j
                self.assertTrue((gap[:,visit].any(1)==visible).all())
                if not visible:
                    np.testing.assert_array_equal(d['policies'][:,j,0],d['policies'][:,j,1])
                q=dict(center=d['center'][:,j].reshape(-1,9,2,2),
                       envelope=raw['envelope'].repeat(2,axis=0))
                for field in ('actual','rotation'):
                    z=raw[field][:,:,visit]
                    q[field]=z.reshape(-1,*z.shape[2:])
                y=references(q)
                self.assertFalse(y['bad_input'].any())
                self.assertTrue((y['truth'].reshape(-1,2).sum(1)==1).all())
                self.assertFalse((y['true_paths']&(d['cuts'][:,j].reshape(-1,24)&3!=0)).any())

    def test_single_schedule_pixels(self):
        # Rendering worlds independently must reproduce the batched camera implementation.
        for law in LAWS:
            f,cam,d=fixture(law)
            t=ALL[:,None]+f['width'][0,:,None]*np.linspace(-.5,.5,9)
            x,_=bodies(t,law,f['parameters'][0],f['rotation'][0])
            x+=f['jitter'][0,None,:,None,None]
            data=image_rows(cam)[0].reshape(2,11,2,120,160)
            for w in range(2):
                for pos in [6,9,10]:
                    selected=np.arange(9)
                    selected[6]=pos
                    separate=integrate(int(f['seed'][0]),f['hom'][0],x[w:w+1,selected],
                                       f['polarity'][0,selected],False)
                    np.testing.assert_array_equal(data[w,selected],separate[1,0])

    def test_prefix_only(self):
        _,cam,d=fixture('E')
        _,twin,z=fixture('Z')
        np.testing.assert_array_equal(image_rows(cam)[:,:,:5],image_rows(twin)[:,:,:5])
        np.testing.assert_array_equal(d['speeds'],z['speeds'])
        np.testing.assert_array_equal(d['choices'],z['choices'])
        fields=np.r_[np.arange(5),4,4,4,4]
        pre=select_camera(cam,fields)
        a=controller(pre,params()[2][0]['meter'])
        fake=cam['pixels'].copy()
        loc=np.repeat(np.indices(cam['counts'].shape)[2].ravel(),cam['counts'].ravel())
        fake[loc>4]=0
        b=controller(select_camera(dict(cam,pixels=fake),fields),params()[2][0]['meter'])
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):
            select_camera(dict(cam,truth=0),fields)
        with self.assertRaises(ValueError):
            decode(dict(pre,seed=0),ALL[:9],params())

    def test_routing_and_no_context(self):
        f,cam,d=fixture('D')
        picks,pred=choose(d,2)
        self.assertTrue((picks[:,-1]==2).all())
        for i in range(len(f['seed'])):
            for j in range(len(CONTROLLERS)):
                np.testing.assert_array_equal(pred[i,j],d['policies'][i,picks[i,j]])
        n=int(cam['counts'][0,0].sum())
        single={k:v[:n] if k in ('index','pixels') else v[:1,:1] if k=='counts' else v[:1]
                for k,v in cam.items()}
        q=predict(single,params())
        for key in ('policies','address','choices'):
            np.testing.assert_array_equal(q[key][0],d[key][0,:1] if key=='choices' else d[key][0,:,:1])

    def test_group_unit(self):
        n=16
        counts={k:np.zeros((n,len(CONTROLLERS),len(METHODS),2),dtype='i1') for k in LAWS}
        keep=np.ones(n,bool)
        counts['D'][:,1,METHODS.index('local'),0]=1
        q=pair_test(counts,keep,0)
        self.assertTrue(q['passed'])
        self.assertEqual((q['wins'],q['losses'],q['gain_points']),(16,0,25.))
        self.assertEqual(q['ci_points'],[25.,25.])
        self.assertEqual(summary(counts,keep,'ED')['packets'],64)
        self.assertLess(upper(0,576),.01)
        self.assertGreater(upper(1,576),.01)


if __name__=='__main__':
    unittest.main()
