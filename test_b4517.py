"""Portability, timing, pairing, and algebra tests on prior development images only."""
import unittest
import numpy as np
from b4515_grid import models
from b4515l_policy import INPUTS
from b4515m_edge import correct,instrument
from b4517_sensor import pilot,frames_before
from b4517_memory import (OPTIONS,prior,update,balance,enrollment,decision,observe,
                           readings_at_entry)
from b4517_develop import ARMS,raw_block,recommended,subset
from b4517_check import exact,algebra,projections

same=np.testing.assert_array_equal


class TestMath(unittest.TestCase):
    def test_twin(self):
        self.assertEqual(exact(),dict(exact_twins=864,strictly_larger_stereo_margin=768))

    def test_direct_minimization(self):
        self.assertEqual(algebra(np.random.default_rng(27))['cases'],640)

    def test_projection(self):
        self.assertLess(projections(np.random.default_rng(19)),1.e-9)

    def test_information_form(self):
        g=np.random.default_rng(38)
        h=g.normal(size=(12,16,2,2))
        block=dict(H=h@h.swapaxes(2,3),z=g.normal(size=(12,16,2)))
        stored=update(None,block)
        self.assertEqual(stored.shape,(12,16,5))
        a,b=prior(update(stored,block))
        same(a,2*block['H'])
        same(b,2*block['z'])

    def test_reflected_cluster(self):
        rng=np.random.default_rng(12)
        t=rng.normal(size=(3,16,7,4))
        h=t.swapaxes(-1,-2)@t
        e=dict(H=h[...,:2,:2],z=h[...,:2,2],g=h[...,:2,3],h=h[...,3,3],u=h[...,2,3],
               var=rng.uniform(.2,1.,(3,16)))
        state=update(None,e)
        other=state.copy()
        other[...,3:]*=-1.
        s=readings_at_entry(e,state,state)
        q=readings_at_entry(e,other,other)
        for name in ['current','entry_fit','commit','profile','paired']:
            for field in s[name]:
                same(s[name][field],q[name][field])
        same(s['memory']['level'],q['reversed']['level'])

    def test_stopping_rule(self):
        expected=np.array([1,2])[None,None,:,None,None]
        ok=np.broadcast_to(expected,(3,11,2,320,11)).copy()
        self.assertIsNone(recommended(ok)['advance'])
        ok[:,ARMS.index('U')]=1
        ok[1:,ARMS.index('current')]=1
        self.assertEqual(recommended(ok)['advance'],'memory')
        ok[2,ARMS.index('memory')]=1
        self.assertEqual(recommended(ok)['advance'],'paired')

    def test_fold_grouping(self):
        ids=np.arange(3*11*2*320).reshape(3,11,2,320)
        data={k:ids for k in INPUTS}
        ix=np.array([7,21,11])
        selected=subset(data,2,ix)
        same(selected['b'],np.concatenate([ids[s,2,y,ix] for y in (0,1) for s in range(3)]))


class TestInput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        row=raw_block(0)
        cls.raw={k:row[k][:2] for k in ['hom','polarity','width','seed','parameters','jitter']}
        cls.meta={k:cls.raw[k] for k in ('hom','polarity','width')}
        vals=[pilot(cls.raw,i) for i in range(2)]
        cls.history=np.stack([x for x,_ in vals],axis=1)
        cls.entry=np.stack([x for _,x in vals],axis=3)
        cls.meter=models()[0]['meter']

    def prefix(self,field=1,condition=1,mode=0):
        return np.concatenate([self.history[field],self.entry[min(field,1),mode,condition,:,None]],1)

    def test_history_match(self):
        for k in range(2):
            same(frames_before(self.raw,k,[None]*4,'F'),self.history[0,k])
        same(self.prefix(1)[:,4],self.prefix(2)[:,4])
        self.assertTrue((self.prefix(1)[:,:4]!=self.prefix(2)[:,:4]).any())
        same(self.prefix(2,0)[:,:4],self.prefix(2,1)[:,:4])

    def test_current_match(self):
        raw=self.prefix()
        balanced,levels=balance(raw,self.meta)
        entry,gain=correct(raw,self.meta)
        same(entry[:,4],balanced[:,4])
        same(gain,levels[:,4])
        old=instrument(balanced,self.meta,self.meter)
        now,state=observe(balanced,self.meta,self.meter)
        self.assertEqual(list(now),OPTIONS)
        self.assertEqual(state.shape,(2,16,5))
        for k in old:
            np.testing.assert_allclose(now['current'][k],old[k],atol=1.e-8,rtol=1.e-8)

    def test_future_independence(self):
        first=balance(self.prefix(condition=0),self.meta)[0]
        second=balance(self.prefix(condition=1),self.meta)[0]
        same(first[:,:4],second[:,:4])
        past={k:v if k=='hom' else v[:,:4] for k,v in self.meta.items()}
        prepared=enrollment(first[:,:4],past)
        original=prepared['history'].copy()
        a=decision(first,self.meta,self.meter,prepared)
        b=decision(second,self.meta,self.meter,prepared)
        same(original,prepared['history'])
        same(a['paired']['b'],b['paired']['b'])
        self.assertFalse(np.array_equal(a['paired']['level'],b['paired']['level']))

    def test_packet(self):
        for d,x in [({**self.meta,'truth':np.zeros(2)},self.prefix()),(self.meta,self.prefix()[:,:4]),
                    (self.meta,self.prefix().astype(float))]:
            with self.assertRaises(ValueError):
                balance(x,d)
        with self.assertRaises(ValueError):
            enrollment(self.prefix(),self.meta)

    def test_passive_diagnostic(self):
        inputs=balance(self.prefix(),self.meta)[0]
        log={}
        a,x=observe(inputs,self.meta,self.meter,log)
        b,y=observe(inputs,self.meta,self.meter)
        same(x,y)
        for label in a:
            for key in a[label]:
                same(a[label][key],b[label][key])
        codes=log['calibration_sign']
        self.assertEqual(codes.shape,(2,2,8,3))
        self.assertTrue(np.isin(codes,[-1,1]).all())
        pair=codes[...,0]==codes[...,1]
        same(codes[...,0][pair],codes[...,2][pair])

    def test_single(self):
        x=balance(self.prefix(),self.meta)[0]
        group,state=observe(x,self.meta,self.meter)
        for i in (0,1):
            one,s=observe(x[i:i+1],{k:v[i:i+1] for k,v in self.meta.items()},self.meter)
            np.testing.assert_allclose(s[0],state[i],atol=1.e-10)
            for label in group:
                for field in INPUTS:
                    np.testing.assert_allclose(one[label][field][0],group[label][field][i],atol=1.e-9)


if __name__=='__main__':
    unittest.main()
