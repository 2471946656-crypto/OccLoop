"""Exercise the public B45.17 packet boundary, decision and interrupted-run invariants."""
from unittest import TestCase
import json
import numpy as np
from b4517_cloud import ROOT,BOUND,sha
from b4517_review import order,claims
from b4517_portable import api

same=np.testing.assert_array_equal


class Portable(TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/'example.npz') as f:
            cls.example=dict(f)
        cls.start={k:v if k=='hom' else v[:5] for k,v in cls.example.items()}

    def test_split_interface(self):
        d=self.example
        assert set(d)=={'gray','hom','times','width','polarity'}
        self.assertEqual(d['gray'].shape,(9,2,120,160))
        plan=api.schedule(**self.start)
        self.assertIn(plan['clock'],'AB')
        same(d['times'][5:8],plan['supplement_seconds'])
        self.assertEqual(plan['exit_seconds'],2.)
        q=api.query(**d)
        self.assertTrue(5<=q.index<9 and q.seconds==d['times'][q.index])
        self.assertTrue(set(q.candidates)<=set([0,1]))
        for bit in [0,1]:
            v=q.resolve(bit)
            self.assertIn(v['forced_exit'],v['candidates'])
            self.assertEqual(v['ambiguous'],len(v['candidates'])==2)

    def test_no_alternate_clock_or_extra_inputs(self):
        d=self.example
        with self.assertRaises(ValueError):
            api.schedule(**d)
        with self.assertRaises(TypeError):
            api.schedule(**self.start,keep=True)
        with self.assertRaises(TypeError):
            api.query(**d,law='D')
        t=d['times'].copy()
        t[5]+=.0001
        with self.assertRaises(ValueError):
            api.query(**{**d,'times':t})
        with self.assertRaises(ValueError):
            api.schedule(**self.start,policy='oracle')

    def test_invalid_camera_packets(self):
        p=self.start
        for k,v in [('gray',np.zeros_like(p['gray'])),('gray',p['gray'].astype(float)),
                    ('width',np.full(5,.035)),('polarity',[0]*5),('times',p['times'][::-1]),
                    ('hom',np.zeros_like(p['hom'])),('hom',np.full_like(p['hom'],np.nan))]:
            with self.subTest(field=k),self.assertRaises(ValueError):
                api.schedule(**{**p,k:v})

    def test_unknown_status_bit(self):
        q=api.query(**self.example)
        for bit in [2,-1,'1',None,1.0]:
            with self.assertRaises(ValueError):
                q.resolve(bit)

    def test_prefix_source_and_individual_replies(self):
        # The public packet is deterministic: first released D/T/J/L group, first world.
        with np.load(ROOT/'design.npz') as g:
            row=int(np.flatnonzero(g['keep'])[0])
            self.assertLess(row,40)
        ledger=json.loads((ROOT/'bound.json').read_bytes())
        c=ledger['clocks']['L'].index('memory_logit48')
        p=ledger['methods'].index('one_guard_dp')
        q=api.query(**self.example)
        with np.load(ROOT/'DTJL_potential.npz') as d:
            t=d['choices'][row,c]
            self.assertEqual(q.index,d['address'][row,t,0]+5)
            self.assertEqual(sum(1<<k for k in q.candidates),d['mask'][row,t,0])
            for bit in [0,1]:
                self.assertEqual(q.resolve(bit)['forced_exit'],d['policies'][row,t,0,p,bit])
        with np.load(ROOT/'bank'/'D_00.npz') as b:
            same(self.start['gray'][:4],b['white'][row,1])
            same(self.start['gray'][4],b['shift_color'][row,1,0])


class Evidence(TestCase):
    def test_intact_prefix(self):
        ledger=json.loads((ROOT/'bound.json').read_bytes())
        checkpoint=json.loads((ROOT/'checkpoint.json').read_bytes())
        self.assertEqual(checkpoint['bound'],BOUND)
        self.assertEqual(set(checkpoint['files']),{name+'_labels.npz' for name in ledger['conditions'][:34]})
        for name,value in checkpoint['files'].items():
            self.assertEqual(sha(ROOT/name),value)

    def test_claims_do_not_follow_an_isolated_win(self):
        tests=[dict(passed=False) for _ in order()]
        self.assertEqual(len(tests),272)
        health=dict(ambiguity=True,retention=True,informative=True)
        tests[50]['passed']=True
        self.assertFalse(claims(health.copy(),tests)['memory'])
        tests[51]['passed']=True
        yes=claims(health.copy(),tests)
        self.assertTrue(yes['memory'])
        self.assertFalse(yes['plug'] or yes['readout'] or yes['system'] or yes['new_lens'])
        self.assertFalse(claims(dict(health,retention=False),tests)['memory'])
        self.assertFalse(claims(health.copy(),[dict(passed=True) for _ in order()])['adaptive'])

    def test_u_exposure_is_the_ordering_family(self):
        tests=[dict(passed=family=='ordering') for family,*_ in order()]
        health=dict(ambiguity=True,retention=True,informative=True)
        flags=claims(health,tests)
        self.assertTrue(flags['clock'])
        self.assertFalse(flags['system'] or flags['memory'] or flags['fisher'])
        tests=[dict(passed=family in ('clock','decoder')) for family,*_ in order()]
        self.assertFalse(claims(dict(ambiguity=True,retention=True,informative=True),tests)['clock'])

    def test_group_effect_sign(self):
        r=json.loads((ROOT/'results.json').read_bytes())
        with np.load(ROOT/'paired.npz') as a,np.load(ROOT/'design.npz') as g:
            same(a['seed'],g['seed'][g['keep']])
            x=a['baseline_minus_candidate']
        self.assertEqual(x.shape,(272,864))
        for row,t in zip(x,r['tests'],strict=True):
            self.assertEqual(int(row.sum()),t['errors'][1]-t['errors'][0])
            self.assertEqual(int((row>0).sum()),t['wins'])
            self.assertEqual(int((row<0).sum()),t['losses'])
