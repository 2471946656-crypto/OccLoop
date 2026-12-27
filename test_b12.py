import csv
import json
import unittest
import numpy as np
import b11
from b12 import ROOT, read, execute, candidates, labels, interval
from b12_policy import Router
from b121 import followup
from b122 import adapt, evidence


class ClosedLoopAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT/'config.json').read_text())

    def test_b11_equivalence(self):
        x = read(100000)[1][:6]
        x = (x-x.mean(2,keepdims=True))/10
        prior = dict(b11.rules(x))
        with np.load('b11/weights1.npz') as f:
            prior['rnn'] = b11.model(x,list(f.values()))
        for k,name in [('rnn','rnn'),('six','six'),('four','b09'),('step','0.25_0_0.9')]:
            router = Router(len(x),k)
            for t in range(40):
                np.testing.assert_allclose(router.pred,prior[name][:,t],atol=1e-12)
                router.advance(x[:,t])

    def test_censored_streams_and_trace(self):
        for start in [102000,105000,108000,111000]:
            data = read(start)
            y = labels(start)
            methods = candidates if start<108000 else followup
            recorded = json.loads((ROOT/f'{start}.json').read_text())
            with (ROOT/f'{start}.csv').open() as f:
                rows = list(csv.DictReader(f))
            diffs = {}
            for name,k,mask,p in methods(self.config):
                out = execute(data,k,mask,p)
                q,keep = out['query'],out['release']
                self.assertTrue((q.reshape(-1,10).sum(1)==5).all())
                self.assertTrue((keep.reshape(-1,10).sum(1)==8).all())
                other = np.where(q[:,:,None,None],data[2],np.nan)
                again = execute((*data[:2],other),k,mask,p)
                for key,v in out.items():
                    np.testing.assert_array_equal(again[key],v)
                subset = [row for row in rows if row['method']==name]
                for key in ['pred','query','release','state','truth']:
                    expected = y if key=='truth' else out[key]
                    np.testing.assert_array_equal([int(r[key]) for r in subset],expected.ravel())
                diffs[name] = ((out['pred']!=y)&keep).sum(1)
                self.assertEqual(diffs[name][1::2].sum(),recorded[name]['multi']['wrong'])
            target = 'rnn_qwr' if start<108000 else 'adaptive_qwr'
            for name,d in diffs.items():
                np.testing.assert_allclose(interval((d-diffs[target])[1::2]),recorded[name]['multi']['ci'])

    def test_causality(self):
        data = read(105000)
        modified = [a.copy() for a in data]
        for a in modified:
            a[:,18:] = 0
        for name,k,mask,p in followup(self.config):
            before = execute(data,k,mask,p)
            after = execute(modified,k,mask,p)
            for key,v in before.items():
                np.testing.assert_array_equal(v[:,:18],after[key][:,:18])
            np.testing.assert_array_equal(before['forecast'][:,18],after['forecast'][:,18])

    def test_order_prior(self):
        data,y = read(114000),labels(114000)
        report = json.loads((ROOT/'order.json').read_text())
        for kind in ('rnn','step'):
            log = execute(data,kind,'qwr',self.config['params'][kind])
            z = evidence(data,log)
            pred,prior = adapt(z)
            np.testing.assert_allclose(prior[:,0],1/6)
            z[:,20:] = 0
            np.testing.assert_allclose(prior[:,:21],adapt(z)[1][:,:21])
            err = ((pred!=y)&log['release'])[1::2].reshape(4,30,2,20).sum((1,3))
            np.testing.assert_array_equal(err,[s['updated'] for s in report[kind]['multi'].values()])
