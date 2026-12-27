import ast
import csv
import json
import unittest
import numpy as np
import torch
from b19_obs import ROOT,T,SPLITS,load,regions
from b19_net import restore,votes
from b19_eval import bayes
from b17_eval import assess


class Drift(unittest.TestCase):
    def test_split(self):
        seen = set()
        for s,n in SPLITS+[(206000,640),(207000,640)]:
            self.assertEqual(n%T,0)
            self.assertFalse(seen.intersection(range(s,s+n)))
            seen.update(range(s,s+n))
            x,y,a = load(s)
            self.assertEqual(len(a),n)
            with np.load(ROOT/f'{s}.npz') as f:
                first = f['frames'][0]
                for j,index in enumerate([1,0,5,4]):
                    np.testing.assert_array_equal(regions(first[index]),x[0,j//2,j%2])
            if s in (203000,206000):
                np.testing.assert_allclose(np.abs(np.diff(a.reshape(-1,T))),2.6)
            if s in (204000,207000):
                self.assertTrue((np.abs(a[4::T]-a[3::T])>9).all())

    def test_causal(self):
        x = torch.from_numpy(load(202000)[0][:2*T])
        z = x.clone()
        z[3,1] = 0
        z[4:T] = 0
        net = restore(19)
        for fn in (net.estimate,lambda h:bayes(h,2,8,.01)):
            a,b = fn(votes(x)),fn(votes(z))
            torch.testing.assert_close(a.flatten()[:7],b.flatten()[:7])
            torch.testing.assert_close(a[T:],b[T:])
        torch.testing.assert_close(net(x,votes(x))[1][3,0],net(z,votes(z))[1][3,0])

    def test_gain(self):
        x = torch.from_numpy(load(202000)[0][:T,:,0])
        y = x.clone()
        y[...,2:5] *= .65
        net = restore(19)
        torch.testing.assert_close(net.memory(x),net.memory(y),atol=1e-6,rtol=1e-5)

    def test_variants(self):
        x,y,a = load(205000)
        with np.load(ROOT/'205000.npz') as f:
            frames = f['frames']
            meta = f['meta']
            cond = f['conditions']
        for v in ('fixed','neutral','unity','matte'):
            with np.load(ROOT/f'205000_{v}.npz') as f:
                np.testing.assert_array_equal(meta,f['meta'])
                np.testing.assert_array_equal(y,f['points'][:,[0,2],1,:4])
                self.assertFalse(np.array_equal(frames,f['frames']))
                if v!='fixed':
                    np.testing.assert_array_equal(a,f['angles'])
                if v!='unity':
                    np.testing.assert_array_equal(cond[:,:,6:],f['conditions'][:,:,6:])
                if v!='matte':
                    np.testing.assert_array_equal(cond[:,:,:6],f['conditions'][:,:,:6])

    def test_reports(self):
        paths = list(ROOT.glob('[0-9]*.csv'))
        self.assertEqual(len(paths),9)
        for path in paths:
            s = path.stem
            _,y,a = load(s)
            stats = json.loads(path.with_suffix('.json').read_text())['counts']
            records = {k:{} for k in stats}
            with path.open() as f:
                for row in csv.DictReader(f):
                    i = int(row['seed'])-int(s.split('_')[0])
                    p,q = [np.array(ast.literal_eval(row[k])).reshape(-1,2) for k in ('entry','exit')]
                    res = assess((p,q,tuple(ast.literal_eval(row['links']))),y[i])
                    self.assertEqual(res,tuple(int(row[k]) for k in ('localized','correct','false_new')))
                    k = row['method']
                    self.assertNotIn(i,records[k])
                    err = np.abs(np.array([float(row[j]) for j in ('inAngle','outAngle')])-a[i]).mean()
                    records[k][i] = (*res,err)
            for k,rows in records.items():
                self.assertEqual(set(rows),set(range(len(y))))
                val = np.array(list(rows.values()))
                self.assertEqual(val[:,:3].sum(0).tolist(),[stats[k][j] for j in ('localized','correct','false_new')])
                self.assertAlmostEqual(val[:,3].mean(),stats[k]['mae'])
