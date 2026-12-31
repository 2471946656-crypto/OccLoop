"""Negative checks for the no-intermediate-reset cloud test."""
import io
import unittest
import numpy as np
import b4517a_direct as replay
import b4517a_capture as capture


class Direct(unittest.TestCase):
    def test_weights_match_production(self):
        self.assertEqual(replay.weights(),capture.params())

    def test_hidden_fields_rejected(self):
        def open_fields(*others):
            f=io.BytesIO()
            np.savez(f,**{k:np.zeros(1) for k in (*replay.CAMERA,*others)})
            f.seek(0)
            return replay.camera(f)
        self.assertEqual(len(open_fields()),8)
        for key in ('index_table','clock','margin','address','status','truth','actual','rotation',
                    'target','seed','keep','center','reading','beta','policies'):
            with self.subTest(key=key),self.assertRaises(ValueError):
                open_fields(key)

    def test_decision_fingerprint_distinguishes_every_field(self):
        data={k:np.zeros((1,2),'i1') for k in replay.DISCRETE}
        data.update({k:np.zeros((1,2)) for k in replay.NUMERIC})
        baseline=replay.signature(data)
        for k in replay.DISCRETE:
            self.assertNotEqual(baseline,replay.signature({**data,k:1+data[k]}))
        for k in replay.NUMERIC:
            self.assertEqual(baseline,replay.signature({**data,k:1+data[k]}))

    def test_one_bad_learned_answer_is_enough(self):
        base={k:np.zeros(1,'i1') for k in replay.DISCRETE}
        base.update({k:np.zeros(1) for k in replay.NUMERIC})
        base['policies']=np.zeros((40,2,5,2,111,2),'i1')
        other={k:v.copy() for k,v in base.items()}
        other['policies'][30,1,4,0,8,1]=1
        other['margin'][0]=.125
        a,d,m=replay.differences(base,other,dict(P=8,G=10))
        self.assertEqual(sum(d.values()),1)
        self.assertEqual(d['policies'],1)
        self.assertEqual(m,dict(P=1,G=0))
        self.assertEqual(a['margin'],.125)


if __name__=='__main__':
    unittest.main()
