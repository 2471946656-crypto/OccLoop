"""Validate position interventions against a separate research implementation."""
import json
import unittest
import numpy as np
import torch
from b446_position import ROOT,OUT,CONDITIONS,ALL,anonymous,inputs,predict,stats,file
from b446_bank import P,TIMES,generator
from b444_physics import measured
from b446_dev import axis_dp
from b446_features import prepare,moments,trace,rows
from b446_model import restore,predict as infer, CFG


class PositionAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        with np.load(ROOT/'decisions.npz',allow_pickle=False) as f:
            cls.d = {k:f[k] for k in f.files}
        cls.summary = json.loads((ROOT/'results.json').read_text(encoding='utf-8'))

    def test_inputs(self):
        rng = np.random.default_rng(116)
        for j in range(0,128,7):
            base,outer,inner,exact = inputs(j)
            with np.load(file(j),allow_pickle=False) as f:
                np.testing.assert_array_equal(base,f['restored'][:,:12])
                for k in ('seed','common','truth'):
                    np.testing.assert_array_equal(self.d[k][j],f[k])
                fn = generator(j)[1]
                p,y = f['params'],f['truth']
                raw = np.stack([fn(TIMES[:12],pp,P[yy]) for pp,yy in zip(p,y)])
                order = rng.random(raw.shape[:-1]).argsort(2)
                shuffled = np.take_along_axis(raw,order[...,None],axis=2)
                np.testing.assert_array_equal(anonymous(shuffled),exact)
            self.assertTrue((np.diff(exact[...,0],axis=2)>=0).all())
            np.testing.assert_array_equal(outer[:,:10],exact[:,:10])
            np.testing.assert_array_equal(outer[:,10:],base[:,10:])
            np.testing.assert_array_equal(inner[:,:10],base[:,:10])
            np.testing.assert_array_equal(inner[:,10:],exact[:,10:])

    def test_counts(self):
        self.assertEqual(self.summary,stats(self.d))
        self.assertEqual(self.d['condition'].tolist(),list(CONDITIONS))
        with np.load(OUT/'stable.npz') as f:
            for k in ('seed','common','truth'):
                np.testing.assert_array_equal(self.d[k],f[k])
            for k in ('axis','anisodp','offers'):
                np.testing.assert_array_equal(self.d[k][:,0],f[k][:,:,0])
            y = f['truth'][:,:,None]
            np.testing.assert_array_equal(self.d['persistent'],np.all(f['axis']!=y,2))
            np.testing.assert_array_equal(self.d['four_harms'],np.all((f['axis']!=y)&(f['anisodp']==y),2))
        for key,ids in [('new',slice(96)),('repeat',slice(96,None))]:
            keep = self.d['common'][ids]
            truth = self.d['truth'][ids][keep]
            for n,tag in enumerate(CONDITIONS):
                row = self.summary[key][tag]
                pred = self.d['axis'][ids,n][keep]
                self.assertEqual(row['errors'],int((pred!=truth).sum()))
                self.assertEqual(row['dp_errors']-row['errors'],row['rescued']-row['harmed'])
                self.assertEqual(row['saved'][0],row['gained']-row['lost'])
                self.assertEqual(row['errors'],row['unavailable']+row['available_but_wrong'])

    def test_future(self):
        x = inputs(63)
        first = predict(x)
        x[:,40:] = x[:,39::-1]
        second = predict(x)
        for k in first:
            np.testing.assert_array_equal(first[k],self.d[k][63])
            np.testing.assert_array_equal(first[k][:,:40],second[k][:,:40])

    def test_research_replay(self):
        model = restore('axis')
        for j in ALL:
            x = inputs(j).reshape(320,12,3,2)
            signals = measured(x)
            logits = np.concatenate([signals['logit'],axis_dp(x)[...,None]],2)
            h,offers,anchor = prepare(logits,CFG['T'])
            feats = h.reshape(4,80,6,-1)
            now = moments(x).reshape(4,80,-1)
            state = trace(now,signals['ok'].reshape(4,80))
            for n,(scene,history) in enumerate([(0,0),(1,1),(2,2),(3,3),(3,0),(0,3)]):
                xrow = rows(feats[scene],now[scene],state[history],'axis')
                mask = offers.reshape(4,80,6)[scene]
                a = anchor.reshape(4,80)[scene]
                pred,_ = infer((xrow,mask,a,h.shape[-1]),*model)
                for k,value in [('axis',pred),('anisodp',a),('offers',mask)]:
                    np.testing.assert_array_equal(self.d[k][j,n],value,err_msg=f'{j} {n} {k}')


if __name__=='__main__':
    unittest.main()
