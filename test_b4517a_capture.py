"""Isolated pre-acquisition checks. These two fixture seeds are not study IDs."""
import unittest
import numpy as np
import b4517a_capture as producer
from b4517a_core import api,AXIS,ORDER,CODES,design_ids,same

FIXTURE=np.array([1471799999,1471799998])


class Exposure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen=api()
        cls.weights=producer.params()
        cls.g=producer.make_grid(FIXTURE,np.array([True,False]))
        cls.raw=producer.render(cls.g,'D')
        cls.p=producer.predict(cls.raw,cls.weights,cls.frozen)

    def test_fixtures_and_release(self):
        a,b=design_ids()
        self.assertFalse(np.intersect1d(FIXTURE,a).size)
        self.assertEqual(len(a),800)
        self.assertEqual(int(b.sum()),720)
        same(b.reshape(40,20).sum(1),np.full(40,18))

    def test_physical_reversal_changes_pixels_but_preserves_brightness_budget(self):
        from b4514_grid import weights
        q=producer.unpack(self.raw)
        self.assertTrue((q[:,:,0]!=q[:,:,1]).any())
        p=self.raw['polarity'][0,:9]
        z=weights(p)[1]
        same(z[...,::-1],weights(-p)[1])
        np.testing.assert_allclose(z.sum(-1),1.,atol=1.e-14,rtol=0)

    def test_prefix_cannot_change_with_reversed_tail_or_release_mask(self):
        raw=dict(self.raw)
        gray=producer.unpack(raw)
        gray=gray[:,:,::-1].copy()
        raw.update(producer.pack(gray))
        raw['keep']=~raw['keep']
        raw['seed']=raw['seed'][::-1]
        raw['parameters']=np.zeros_like(raw['parameters'])
        q=producer.predict(raw,self.weights,self.frozen)
        same(q['clock'],self.p['clock'])
        same(q['margin'],self.p['margin'])

    def test_predict_ignores_nonvisual_fields(self):
        raw={k:self.raw[k] for k in ('white','entry','hom','width','polarity','index','counts','pixels')}
        q=producer.predict(raw,self.weights,self.frozen)
        for k in q:
            same(q[k],self.p[k])

    def test_one_branch_matches_standalone(self):
        r=self.raw
        pix=producer.unpack(r)
        dp=producer.METHODS.index(CODES['G'])
        for i,j,w in [(0,0,0),(1,1,1)]:
            t=self.p['clock'][i,j]
            ix=ORDER[t]
            for c in range(5):
                chosen=np.stack([pix[i,j,int(c==p+1),w,k-5] for p,k in enumerate(ix[5:])])
                gray=np.concatenate([r['white'][i],r['entry'][i,j][None],chosen])
                req=self.frozen.query(gray,r['hom'][i],r['width'][i,ix],r['polarity'][i,ix],AXIS[ix])
                z=(i,j,c,w)
                self.assertEqual(req.index,5+self.p['address'][z])
                self.assertEqual(self.p['mask'][z],sum(1<<a for a in req.candidates))
                same([req.resolve(b)['forced_exit'] for b in (0,1)],self.p['policies'][z][dp])

    def test_common_query_and_blind_answers(self):
        blind=producer.METHODS.index(CODES['B'])
        u=self.p['policies'][...,blind,:]
        same(u[...,0],u[...,1])
        same(self.p['address'],abs(self.p['reading'][...,5:,8]).argmax(-1))

    def test_reject_extra_images(self):
        raw=self.raw
        with self.assertRaises(AssertionError):
            producer.choose(self.frozen,raw['white'],raw['hom'],raw['width'],raw['polarity'])
        with self.assertRaises(AssertionError):
            producer.complete(raw['entry'],raw['hom'],raw['width'],raw['polarity'],AXIS,self.weights)


if __name__=='__main__':
    unittest.main()
