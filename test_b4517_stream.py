"""State machine and isolation tests for the causal B45.17 streaming interface."""
import unittest
from unittest.mock import patch
import numpy as np
from b4517_bench import ROOT,inputs,batch,live,cases
from b4517_stream import export


class Streaming(unittest.TestCase):
    def setUp(self):
        with np.load(ROOT/'example.npz') as f:
            self.data=dict(f)
        x=self.data
        self.pairs=list(zip(x['gray'],x['width'],x['polarity'],x['times'],strict=True))
        self.stream=live.Stream(x['hom'])

    def test_export(self):
        self.assertEqual((ROOT/'online.py').read_bytes().replace(b'\r\n',b'\n'),export())

    def test_stepwise(self):
        ref=batch.query(**self.data)
        expected=batch.schedule(**{k:v if k=='hom' else v[:5] for k,v in self.data.items()})
        for i,pair in enumerate(self.pairs):
            self.assertEqual(self.stream.expected_seconds,pair[-1])
            out=self.stream.push(*pair)
            if i==4:
                self.assertEqual(out['clock'],expected['clock'])
                self.assertAlmostEqual(out['margin'],expected['margin'],places=10)
                self.assertEqual(out['supplement_seconds'],expected['supplement_seconds'])
            elif i==8:
                self.assertEqual(out.index,ref.index)
                self.assertEqual(out.seconds,ref.seconds)
                for bit in (0,1):
                    self.assertEqual(out.resolve(bit),ref.resolve(bit))
            else:
                self.assertIsNone(out)
        self.assertIsNone(self.stream.expected_seconds)
        with self.assertRaises(RuntimeError):
            self.stream.push(*self.pairs[0])

    def test_does_not_retain_camera_buffers(self):
        self.data['hom'][:]=0
        for i,(gray,w,p,t) in enumerate(self.pairs):
            img=gray.copy()
            out=self.stream.push(img,w,p,t)
            img[:]=0
            slots=[getattr(self.stream,key) for key in self.stream.__slots__]
            arrays=[v for v in slots if isinstance(v,np.ndarray)]
            self.assertEqual(sum(v.nbytes for v in arrays),960+144)
            self.assertTrue(all(v.flags.owndata for v in arrays))
            self.assertFalse(any(np.shares_memory(v,img) for v in arrays))
            self.assertEqual(self.stream.state_bytes,960)
        self.assertEqual(out.resolve(0)['forced_exit'],0)

    def test_bad_inputs_do_not_advance(self):
        g,w,p,t=self.pairs[0]
        for args in [(g,w,p,t+.25),(g[:1],w,p,t),(g.astype(float),w,p,t),(g,w,0,t),
                     (g,.023,p,t),(g,[w],p,t),(g,w,p,np.inf),(g,w,p,None),
                     (np.zeros_like(g),w,p,t)]:
            with self.assertRaises(ValueError):
                self.stream.push(*args)
            self.assertEqual(self.stream.expected_seconds,t)
        self.stream.push(*self.pairs[0])
        with self.assertRaises(ValueError):
            self.stream.push(*self.pairs[0])

    def test_wrong_clock(self):
        for pair in self.pairs[:5]:
            plan=self.stream.push(*pair)
        unexpected=.375 if plan['clock']=='B' else .75
        for value in [unexpected,0.,1.]:
            with self.assertRaises(ValueError):
                self.stream.push(*self.pairs[5][:3],value)
        self.assertEqual(self.stream.expected_seconds,plan['supplement_seconds'][0])

    def test_failed_last_step_does_not_poison_session(self):
        for pair in self.pairs[:8]:
            self.stream.push(*pair)
        before=[getattr(self.stream,k).copy() for k in ('_center','_rate','_history')]
        with patch.object(live,'_finish',side_effect=ValueError('Injected failure')):
            with self.assertRaises(ValueError):
                self.stream.push(*self.pairs[8])
        for prev,k in zip(before,('_center','_rate','_history')):
            np.testing.assert_array_equal(prev,getattr(self.stream,k))
        self.assertEqual(self.stream.expected_seconds,2.)
        self.assertEqual(self.stream.push(*self.pairs[8]).index,7)

    def test_independent_streams(self):
        other=live.Stream(self.data['hom'])
        for i in range(4):
            self.stream.push(*self.pairs[i])
        self.assertEqual(other.expected_seconds,-1.)
        self.assertFalse(np.shares_memory(other._history,self.stream._history))
        self.assertEqual(self.stream.expected_seconds,0.)

    def test_eligibility_and_crossover(self):
        rows=[r for r,_ in cases(inputs())]
        self.assertEqual(len(rows),1024)
        self.assertEqual(len({r['row'] for r in rows}),16)
        self.assertEqual(len({r['condition'] for r in rows}),32)
        self.assertEqual({r['block'] for r in rows},set(range(0,48,3)))
        for i,x in enumerate(rows):
            self.assertEqual(i,x['case'])
            self.assertEqual(x['first'],('batch','stream')[i%2])
        for order in ('batch','stream'):
            for w in (0,1):
                self.assertEqual(sum(r['first']==order and r['world']==w for r in rows),256)


if __name__=='__main__':
    unittest.main()
