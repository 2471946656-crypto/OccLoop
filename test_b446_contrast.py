"""Independent accounting for the post-test matched-target comparison."""
import json
import unittest
import numpy as np
import torch
from b446_contrast import (controls,replay,summarize,FOLDER,observations,MODELS,METHODS)
from b446_contrast_fit import (start,targets,original,loss)
from b446_dev import schedule,axis_dp,OUT,GROUPS
from b444_physics import measured
from b446_features import moments
from b446_model import inputs,pairs,criterion,decide
from b446_contrast_fit import gains


def stage(name,limit=None):
    data = []
    for _,_,filename,family in schedule()[name][:limit]:
        with np.load(filename,allow_pickle=False) as f:
            c = f['restored'][:,:12]
            scores = measured(c)
            data.append(dict(z=np.concatenate([scores['logit'],axis_dp(c)[...,None]],2),
                             mom=moments(c),valid=scores['ok'],y=f['truth'],
                             seed=f['seed'],group=GROUPS.index(family)))
    out = {k:np.stack([b[k] for b in data]) for k in data[0]}
    with np.load(OUT/'splits.npz') as split:
        np.testing.assert_array_equal(out['seed'],split[name][:limit])
    return out


class Objective(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.nets = controls()
        cls.fit = json.loads((FOLDER/'fit.json').read_text())
        cls.results = json.loads((FOLDER/'results.json').read_text())
        cls.data = []
        for name in ('stable','switched'):
            with np.load(FOLDER/(name+'.npz'),allow_pickle=False) as f:
                cls.data.append({k:f[k] for k in f.files})

    def test_losses(self):
        rows = torch.tensor([[.2,.5,.3],[.6,.2,.2],[.1,.8,.1]])
        y = torch.tensor([2,0,1])
        torch.testing.assert_close(loss(rows.log(),y,'square'),torch.tensor([.81,.36,0.]))
        torch.testing.assert_close(loss(torch.tensor([[.1],[-.4],[0.]]),y,'scalar'),
                                   torch.tensor([.81,.36,0.]))

    def test_training_examples(self):
        f = stage('fit',8)
        features = inputs(f,'axis')
        m = original('axis')
        data = pairs(features,f,m)
        x,y,w = data
        n = len(x)//2
        self.assertTrue(torch.equal(y[n:],2-y[:n]))
        self.assertTrue(torch.equal(w[:n],w[n:]))
        self.assertTrue(torch.equal(x[:n,:35],x[n:,35:70]))
        self.assertTrue(torch.equal(x[:n,70:],x[n:,70:]))
        for a,b in zip(targets(data,'one'),data):
            self.assertTrue(torch.equal(a[:n],b[:n]) and torch.equal(a[n:],b[:n]))

    def test_alignment(self):
        v = stage('val')
        features = inputs(v,'axis')
        for tag in MODELS:
            info = original(tag)
            ref = start('original',info['seed'],119)
            expected = torch.get_rng_state()
            self.assertEqual(len({m['order_sha256'] for m in self.fit[tag].values()}),1)
            for kind,row in self.fit[tag].items():
                self.assertEqual(row['selected'],min(row['epochs']))
                init = start(kind,row['seed'],119)
                self.assertTrue(torch.equal(torch.get_rng_state(),expected))
                for a,b in zip(list(ref.parameters())[:4],list(init.parameters())[:4]):
                    self.assertTrue(torch.equal(a,b))
                args = self.nets[kind+'_'+tag]
                score = gains(features,*args)
                ids = decide(score,features[1],features[2])
                self.assertEqual(criterion(ids,v,features[2]),row['selected'][:3])

    def test_recorded(self):
        self.assertEqual(self.results,summarize(*self.data))
        for tag,d,sl in [('new',self.data[0],slice(96)),('repeat',self.data[0],slice(96,None)),
                         ('switched',self.data[1],slice(None))]:
            mask = d['common'][sl]
            target = d['truth'][sl][mask,None]
            base = d['anisodp'][sl][mask]
            allowed = d['offers'][sl][mask]&(np.arange(6)!=base[...,None])
            for name in MODELS:
                for kind in METHODS:
                    field = kind+'_'+name
                    g = d['gain_'+field][sl][mask]
                    choice = np.where(allowed,g,-np.inf)
                    pred = np.where(choice.max(-1)>0,choice.argmax(-1),base)
                    np.testing.assert_array_equal(pred,d[field][sl][mask])
                    row = self.results[tag][name][kind]
                    self.assertEqual(row['persistent'],int(np.all(pred!=target,1).sum()))
                    self.assertEqual(row['errors'],int((pred!=target).sum()))
                    self.assertEqual(row['rescued'],int(np.count_nonzero((base!=target)&(pred==target))))
                    self.assertEqual(row['harmed'],int(np.count_nonzero((base==target)&(pred!=target))))

    def test_replay(self):
        evidence = observations()
        for flag,record in enumerate(self.data):
            again = replay(evidence,self.nets,bool(flag))
            for k in record:
                np.testing.assert_array_equal(record[k],again[k],err_msg=k)


if __name__=='__main__':
    unittest.main()
