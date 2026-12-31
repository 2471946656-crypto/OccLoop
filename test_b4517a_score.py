"""B45.17a pre-unblinding tests. No scored or study image files required."""
import unittest
from fractions import Fraction
from unittest.mock import patch
from collections import Counter
import numpy as np
import b4517a_score as primary
import b4517a_verify as audit
import b4517a_review as secondary
import b4517a_stream as stream
from b4517a_core import same
import test_b4517a_capture as fixture


class Loss(unittest.TestCase):
    def test_four_contingencies(self):
        # 1 -> correction, 1 -> damage. Paired with both latent states.
        e=np.array([[[1,0],[0,1],[1,0],[0,1],[0,0],[1,1]]],dtype='i2')
        s=np.array([[True,True,False,False,True,False]])
        base,exact,bad,actual=primary.risk(e,s)
        same(exact,[[0,1,1,0,0,1]])
        same(bad,[[1,0,0,1,0,1]])
        same(actual,[[1,19,19,1,0,20]])
        info,t,b=primary.aggregate(e,s)
        same(t,b)
        for j in ('corrected_on_true1','damaged_on_true1','corrected_on_false1','damaged_on_false1'):
            self.assertEqual(info[j],1)
        one,zero=secondary.expectation(s,e.astype(bool),{k:str(v) for k,v in info.items()})
        same(one,t)
        same(zero,b)

    def test_account_for_false_alarms(self):
        e=np.tile(np.array([0,1],'i2'),(7,8,1))
        s=np.zeros((7,8),bool)
        d,cost,base=primary.aggregate(e,s)
        self.assertEqual(d['net_vs_fixed20'],-56)
        self.assertEqual(d['accurate'],0)
        self.assertEqual(d['damaged_on_false1'],56)
        same(cost,np.full(7,8))
        same(base,np.zeros(7))

    def test_sign_test_count_groups(self):
        self.assertEqual(secondary.sign_test(0,0),1)
        self.assertEqual(secondary.sign_test(3,0),Fraction(1,4))
        self.assertEqual(secondary.sign_test(9,1),Fraction(22,1024))
        a=np.zeros(720,'i4')
        b=np.zeros_like(a)
        b[0]=640
        with patch.object(primary,'bootstrap',return_value=(0,1280,'synthetic')):
            d,delta=primary.contrast(a,b,0,32)
        self.assertEqual((d['wins'],d['losses'],d['ties']),(1,0,719))
        self.assertEqual(d['verdict'],'unresolved')
        self.assertEqual(d['net'],32)

    def test_direction_and_family_cutoff(self):
        a=np.zeros(720,'i4')
        for n,want in [(9,'unresolved'),(10,'better')]:
            b=np.zeros_like(a)
            b[:n]=1
            with patch.object(primary,'bootstrap',return_value=(1,16,'synthetic')):
                d,_=primary.contrast(a,b,1,8)
                self.assertEqual(d['verdict'],want)
        with patch.object(primary,'bootstrap',return_value=(-16,-1,'synthetic')):
            d,_=primary.contrast(b,a,1,8)
            self.assertEqual(d['verdict'],'worse')
        with patch.object(primary,'bootstrap',return_value=(0,16,'synthetic')):
            d,_=primary.contrast(a,b,1,8)
            self.assertEqual(d['verdict'],'unresolved')

    def test_independent_resampling(self):
        values=np.arange(720,dtype='i8')%27-13
        self.assertEqual(primary.bootstrap(values,23),secondary.resample(values,23))

    def test_safety_threshold(self):
        v=primary.upper(0,720)
        self.assertLess(v,.01)
        self.assertGreater(primary.upper(1,720),.01)
        self.assertAlmostEqual((1-v)**720,.05/40,14)

    def test_keep_correct_path_and_both_worlds(self):
        shape=(720,1,1,2)
        p=dict(mask=np.full(shape,3,'u1'),cuts=np.zeros((*shape,24),'u1'),
               policies=np.zeros((*shape,1,2),'i1'),available=np.ones(shape,bool))
        y=dict(truth=np.zeros(shape,'i1'),true_paths=np.zeros((*shape,24),bool),
               bad_input=np.zeros(shape,bool),max_error=np.zeros(shape))
        y['truth'][...,1]=1
        y['true_paths'][...,0,0]=True
        y['true_paths'][...,1,1]=True
        def check():
            return primary.safety('F',0,0,p,y)
        self.assertTrue(check()['passed'])
        # Deleting a true path alone is a failure, even with the right exit still retained.
        p['cuts'][0,0,0,1,1]=1
        report=check()
        self.assertFalse(report['passed'])
        self.assertEqual((report['removed'],report['excluded']),(1,0))
        p['cuts'][0,0,0,1,1::2]=1
        p['mask'][0,0,0,1]=1
        report=check()
        self.assertEqual((report['lost_groups'],report['excluded']),(1,1))
        self.assertGreater(report['upper'],.01)

    def test_expected_aggregation_axes(self):
        laws={}
        for law in ('F','D','FT','DT'):
            state=np.zeros((720,2,5,2),bool)
            state[:,:,2]=True
            parts={k:np.zeros((*state.shape,2),'i2') for k in 'GPLB'}
            parts['P'][:,:,2,:,0]=1
            parts['G'][:,:,0,:,1]=1
            laws[law]=(parts,state)
        with patch.object(primary,'bootstrap',return_value=(-1,1,'synthetic')):
            tests,loss,mix,net,by_group=primary.assemble(laws)
        self.assertEqual((len(tests),len(loss),len(mix)),(24,16,12))
        # Normal G misreports cost 8 twentieths, P saves 8*19 at the second slot.
        same(net[0],np.full(720,-8))
        same(net[7],np.full(720,8*19))
        same(net[9],np.full(720,-8))
        same(net[:12],net[12:])
        same(by_group[1,2],np.full(720,8))
        self.assertEqual(tests[7]['n'],23040)

    def test_invalid_manifest_fails_before_unblinding(self):
        with patch.object(primary,'digest',return_value='1'*64),patch.object(primary,'bound') as f:
            with self.assertRaises(AssertionError):
                primary.main('0'*64,False)
            f.assert_not_called()


class SensorReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The two hold-out-safe synthetic fixtures in the capture tests.
        if not hasattr(fixture.Exposure,'raw'):
            fixture.Exposure.setUpClass()
        cls.raw=fixture.Exposure.raw
        cls.p=fixture.Exposure.p
        with patch.object(primary,'SIZE',len(cls.raw['seed'])):
            cls.y=primary.label_block(cls.raw,cls.p)

    def test_camera_to_two_answers(self):
        checks=Counter()
        audit.block(self.raw,fixture.Exposure.g,self.p,self.y,'D',audit.load_models(),checks)
        self.assertEqual(checks['packets'],40)
        self.assertEqual(checks['conditional_answers'],8880)
        self.assertEqual(checks['paths'],960)
        self.assertEqual(checks['clocks'],4)
        self.assertEqual(checks['white_images']+checks['entry_images']+checks['tail_images'],216)

    def test_query_follows_observed_packet(self):
        s=self.y['status']
        self.assertFalse(s[:,:,0].any())
        for k in range(4):
            same(s[:,:,k+1],self.p['address'][:,:,k+1]==k)
        self.assertFalse(self.y['changed_pixels'][:,:,0].any())
        self.assertTrue(self.y['changed_pixels'][:,:,1:].any())

    def test_forked_stream(self):
        data=stream.inputs(self.raw)
        checks=Counter()
        col=audit.turns.METHODS.index('one_guard_dp')
        program=stream.stream_class()
        for i in range(2):
            for rig in (0,1):
                stream.check(data,i,rig,program,self.p,col,checks)
        self.assertEqual(checks['packets'],40)
        self.assertEqual(checks['pushes'],180)
        self.assertEqual(checks['answers'],80)
        self.assertEqual(checks['query_on_reversal'],self.y['status'].sum())

    def test_detect_pixel_tamper(self):
        bad={**self.raw,'pixels':self.raw['pixels'].copy()}
        bad['pixels'][0]=0
        with self.assertRaises(AssertionError):
            audit.uncompress(bad)
        other={**self.raw,'white':self.raw['white'].copy()}
        other['white'][0,0,0,0,0]^=1
        with self.assertRaises(AssertionError):
            audit.project(other,fixture.Exposure.g,audit.uncompress(other),'D',Counter())


if __name__=='__main__':
    unittest.main()
