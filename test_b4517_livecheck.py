"""Tests for camera selection and frozen-input separation."""
from itertools import product
import unittest
import numpy as np
from b4517_livecheck import ROOT,inputs,exclusions,stream_class,decisions,camera,read_shard,play,compare
from b4517_bench import pack


class BufferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/'design.npz') as z:
            cls.keep,cls.axis,cls.order=[z[k] for k in ('keep','stamps','select')]
        cls.bank=read_shard('D',0)

    def test_skip_only_completed_ids(self):
        skip=exclusions(self.keep)
        self.assertEqual(len(skip),16)
        self.assertEqual({j//20 for j in skip},set(range(0,48,3)))
        self.assertTrue(self.keep[list(skip)].all())

    def test_single_pair_looks_like_archived_packet(self):
        with np.load(ROOT/'bank'/'D_00.npz') as z:
            b=dict(z)
        # An alternate reader for the two clocks and both single-lens choices.
        for lens in (0,1):
            i=int(np.flatnonzero(b['lens']==lens)[0])
            for f,rig,w,k in product('GTXH','CJ',(0,1),(1,2)):
                expected=pack(b,i,f,rig,w,k)
                buf=np.full((2,120,160),255,'u1')
                for a,t in enumerate(self.order[k]):
                    camera(self.bank,i,f,rig,w,t,buf)
                    np.testing.assert_array_equal(buf,expected['gray'][a])
                    buf.fill(255)

    def test_example_with_recycled_buffers(self):
        # This public fixture is not part of the supplementary outcome count.
        table=decisions('D',inputs())['T','J']
        row=int(np.flatnonzero(self.keep)[0])
        out=play(stream_class(),self.bank,self.axis,self.order,row,'T','J',0)
        self.assertEqual((out[0],out[2].index,out[2].resolve(0)['forced_exit']),(2,7,0))
        self.assertLessEqual(compare(out,table,row,0),1.e-9)
        table['exit'][row,2,0,1]^=1
        with self.assertRaises(AssertionError):
            compare(out,table,row,0)


if __name__=='__main__':
    unittest.main()
