"""No evaluation outcomes or groups are required for these checks."""
import unittest
import numpy as np
from b4514_grid import weights,TAPS
from b4515l_develop import mosaic
from b4515l_edge import localize,combine,code,instrument,PARITY,DXY
from b4515l_policy import expand,fit,apply,matrices,NAMES


class TestEdge(unittest.TestCase):
    def test_equal_mass(self):
        for sign in [-1,1]:
            tap=weights(np.full(9,sign))
            for j in range(2):
                plus=(40+9*TAPS*sign*(1-2*j))/360
                np.testing.assert_allclose(plus,tap[1,4,j],rtol=0,atol=1.e-15)
                self.assertAlmostEqual(plus@TAPS/8,sign*(1-2*j)*.1875)
                self.assertAlmostEqual(plus.sum(),1.)
        self.assertEqual(PARITY.sum(),0)
        np.testing.assert_array_equal(PARITY[:,1:],-PARITY[:,:-1])
        np.testing.assert_array_equal(PARITY[1:],-PARITY[:-1])

    def test_sensor_coordinates(self):
        hom=np.broadcast_to(np.eye(3),(3,2,3,3))
        center=np.array([[[30.,70.],[31.,70.]],[[52.2,41.6],[67.2,41.6]],[[14.,14.],[93.,40.]]])
        expected=np.ones((3,2,2,289),int)
        for i in range(3):
            for k in range(2):
                for t,(dx,dy) in enumerate(DXY):
                    a,b=np.rint(center[i,k]).astype(int)
                    expected[i,:,k,t]=(-1)**int(a+b+dx+dy)
        np.testing.assert_array_equal(code(center,hom),expected)

    def test_one_scalar_per_pixel(self):
        r=np.random.default_rng(88)
        a,b=r.integers(0,256,(2,2,120,160),dtype='u1')
        x=mosaic(a,b)
        self.assertEqual(x.shape,a.shape)
        self.assertEqual(x.dtype,np.uint8)
        a[:,PARITY<0]=7
        b[:,PARITY>0]=11
        np.testing.assert_array_equal(mosaic(a,b),x)
        with self.assertRaises(ValueError):
            mosaic(a.astype(float),b)

    def test_remove_shift_and_brightness(self):
        rng=np.random.default_rng(46)
        A=rng.normal(size=(8,77,3))
        A[:,:,2]=1
        weight=rng.uniform(.1,1.,(8,77))
        q=rng.normal(size=(8,77))
        r=q+.5*np.einsum('...pi,...i->...p',A,rng.normal(size=(8,3)))
        residual=localize(A,q,r,weight)
        np.testing.assert_allclose(residual[...,0],residual[...,1],rtol=0,atol=5.e-8)
        np.testing.assert_allclose((A.transpose(0,2,1)*weight[:,None,:])@residual,0.,
                                   rtol=0,atol=5.e-8)

    def test_ratio_and_sign(self):
        rng=np.random.default_rng(74)
        q=rng.normal(size=(2,2,4,2,2,33))
        w=rng.random(q.shape)
        for k in [-1.,0.,1.]:
            t,p=combine(q,k*q,w)
            np.testing.assert_allclose(t,k,rtol=0,atol=1.e-10)
            self.assertTrue((p>0).all())
            np.testing.assert_array_equal(combine(-q,k*q,w)[0],-t)
        t,p=combine(0*q,q,w)
        self.assertFalse(t.any() or p.any())

    def test_no_hidden_state(self):
        with self.assertRaises(ValueError):
            instrument(np.zeros((1,5,2,120,160),'u1'),dict(seed=12),None)
        with self.assertRaises(ValueError):
            instrument(np.zeros((1,6,2,120,160),'u1'),{},None)


class TestLinear(unittest.TestCase):
    def setUp(self):
        g=np.random.default_rng(345)
        t=g.normal(size=(100,16))+np.repeat([0.,1.],50)[:,None]
        p=g.uniform(0.,9.,t.shape)
        self.obs=dict(level=t,precision=p,raw=t,raw_precision=p,between=t,b=np.ones(100))

    def test_views(self):
        a,b=matrices(self.obs)
        np.testing.assert_array_equal(a[:,2],self.obs['level'][:,[10,11]].mean(1))
        y=expand(self.obs['level'],self.obs['precision'])
        self.assertEqual(y.shape,(100,48))
        np.testing.assert_array_equal(b[4],y[:,::2])
        np.testing.assert_array_equal(b[5],y[:,1::2])
        with self.assertRaises(ValueError):
            matrices(dict(**self.obs,beta=np.zeros(100)))

    def test_one_history_at_a_time(self):
        model=fit(self.obs)
        rows=apply(self.obs,model)
        self.assertEqual(rows['choices'].shape,(100,len(NAMES)))
        for j in [0,20,51,80]:
            x=apply({k:v[j:j+1] for k,v in self.obs.items()},model)
            np.testing.assert_array_equal(x['choices'][0],rows['choices'][j])
            np.testing.assert_allclose(x['margins'][0],rows['margins'][j],rtol=0,atol=1.e-10)
        for k,v in model.items():
            self.assertEqual(v['errors'],int(np.sum(rows['choices'][:,NAMES.index(k)]!=
                                                       np.repeat([1,2],50))))
            if 'gradient' in v['diagnostic']:
                self.assertLess(v['diagnostic']['gradient'],1.e-11)


class TestLocked(unittest.TestCase):
    def test_order_and_budgets(self):
        import b4515l_spec as spec
        self.assertEqual(len(spec.TESTS),64)
        self.assertEqual(len(spec.CONDITIONS),32)
        self.assertEqual(spec.PHYSICAL,96)
        self.assertEqual(len({tuple(x) for x in spec.SELECT}),3)
        for seq in spec.SELECT:
            self.assertEqual(len(set(seq)),9)
            self.assertEqual(list(seq[:5]),list(range(5)))
            self.assertEqual(int(seq[-1]),8)
            self.assertTrue((np.diff(spec.ALL[seq])>0).all())
        for i,x in enumerate(spec.TESTS):
            self.assertEqual(x[0],['FD','T'][i%2])
            self.assertIn(x[4],spec.CHOICES[x[3]])
            if x[6]!='U':
                self.assertIn(x[7],spec.CHOICES[x[6]])
                self.assertEqual(x[1],'identity')
                self.assertLess(i,62)
            else:
                self.assertGreaterEqual(i,62)
                self.assertEqual(x[1],'timing')

    def test_binomial(self):
        from b4515l_score import upper
        self.assertLess(upper(0,792),.01)
        self.assertGreater(upper(1,792),.01)
        self.assertAlmostEqual((1-upper(0,792))**792,.05/96,places=12)

    def test_estimators_input(self):
        import b4515l_bank as bank
        with self.assertRaises(ValueError):
            bank.predict(dict(seed=0),'M',None,None)
        with self.assertRaises(ValueError):
            bank.camera({},'J','U')

    def test_synthetic_packet(self):
        # Smoke test only. This ID is outside both development and evaluation lists.
        import b4515l_bank as bank
        import b4515l_score as score
        g=bank.design()
        self.assertNotIn(451622,g['seed'])
        demo=bank.render(np.array([451622]),'D',g['hom'],np.array([-.006]))
        fixed=bank.calibrated()
        models=bank.params()
        for s in ['C','S','J','R']:
            source=bank.camera(demo,s,'W')
            other=bank.camera(demo,s,'M')
            for k in ['hom','width','polarity']:
                np.testing.assert_array_equal(source[k],other[k])
            a,b=[score.image_rows(x) for x in [source,other]]
            ix=np.arange(11)!=4
            np.testing.assert_array_equal(a[:,:,ix],b[:,:,ix])
            even=PARITY.ravel()==1
            np.testing.assert_array_equal(a[:,:,4][:,:,:,even],b[:,:,4][:,:,:,even])
            np.testing.assert_array_equal(b[:,0,:5],b[:,1,:5])
        for arm,x in zip(['W','M'],[source,other]):
            y=bank.predict(x,arm,models,fixed)
            np.testing.assert_array_equal(y['choices'][0,:3],[0,1,2])
            self.assertTrue(np.isin(y['choices'][0,3:],[1,2]).all())
            if arm=='M':
                y.update(bank.uniform(x,demo['flat'],models,fixed[0]['flat']))
            m=score.timing(y,'D',arm,fixed[0][bank.EXPOSURE[arm]])
            np.testing.assert_array_equal(m['local'],y['choices'][:,-len(NAMES):]!=2)

    def test_nested_corners(self):
        import b4515l_score as score
        n=score.N
        def make(arm,target,h):
            truth=np.broadcast_to([0,1],(n,3,2))
            options=np.zeros((n,3,2,len(score.METHODS),2),'i1')
            options[:,target]=truth[:,target,:,None,None]
            return dict(truth=truth,policies=options,
                        choices=np.full((n,len(score.CHOICES[arm])-1),h,'i1'))
        mask=np.arange(n)%10!=0
        result=score.corners(make('W',2,1),make('M',1,2),mask)
        self.assertEqual(result['all'],[880,0,0,880])
        self.assertEqual(result['release'],[792,0,0,792])

    def test_equal_risk_direction(self):
        import b4515l_score as score
        for a in [-1,0,1]:
            r=score.compare(np.full(792,a,dtype=int),4,0)
            self.assertEqual(r['passed'],a==1)
            self.assertEqual(r['worse'],a==-1)
            self.assertEqual(r['gain_points'],25.*a)


if __name__=='__main__':
    unittest.main()
