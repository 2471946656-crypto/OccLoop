import ast
import csv
import json
import unittest
import numpy as np
import torch
from b17_eval import assess
from b18_model import ROOT,SPLITS,restore,proposals,load


class Stereo(unittest.TestCase):
    def test_inputs(self):
        seen = set()
        for s,n in SPLITS:
            group = set(range(s,s+n))
            self.assertFalse(group & seen)
            seen |= group
            x,y,a = load(s)
            with np.load(ROOT/f'{s}.npz') as f:
                frames = f['frames']
                self.assertEqual(frames.shape,(n,6,72,96,3))
                self.assertTrue((frames[:,1]!=frames[:,5]).any((1,2,3)).all())
                for i in (0,n//2,n-1):
                    for k,j in enumerate([1,0,5,4]):
                        np.testing.assert_array_equal(proposals(frames[i,j]),x[i,k//2,k%2])
                np.testing.assert_array_equal(y,f['points'][:,[0,2],1,:4])
                if 184000<=s<=186000 or s>=190000:
                    self.assertTrue(np.all(a>45))
                else:
                    self.assertTrue(np.all(a<=45))

    def test_gate(self):
        x = torch.from_numpy(load(185000)[0][:25])
        net = restore(18,'wide')
        g,s = net(x)
        rev = x.clone()
        rev[:,:,1] = rev[:,:,1].flip(2)
        torch.testing.assert_close(g,net(rev)[0])
        rev[:,1] = 0
        torch.testing.assert_close(g[:,0],net(rev)[0][:,0])
        rev[:,:,1] = 0
        self.assertFalse((net(rev)[0]>-19).any())
        rev = x.clone()
        rev[:,:,1] = 0
        torch.testing.assert_close(s,net(rev)[1])
        mono = restore(18,'mono')
        torch.testing.assert_close(mono(x)[0],mono(rev)[0])

    def test_scores(self):
        for prefix,starts in [('',[183000,184000]),('wide',[183000,184000,185000,186000]),
                              ('pose',[190000,191000])]:
            for start in starts:
                _,truth,_ = load(start)
                table = json.loads((ROOT/f'{prefix}{start}.json').read_text())['counts']
                rows = {k:{} for k in table}
                with (ROOT/f'{prefix}{start}.csv').open() as f:
                    for r in csv.DictReader(f):
                        i = int(r['seed'])-start
                        a,b = [np.array(ast.literal_eval(r[k])).reshape(-1,2) for k in ['entry','exit']]
                        res = assess((a,b,tuple(ast.literal_eval(r['links']))),truth[i])
                        self.assertEqual(res,tuple(int(r[k]) for k in ['localized','correct','false_new']))
                        self.assertNotIn(i,rows[r['method']])
                        rows[r['method']][i] = res
                for k,t in rows.items():
                    self.assertEqual(set(t),set(range(400)))
                    self.assertEqual(list(table[k].values()),np.array(list(t.values())).sum(0).tolist())

    def test_paired(self):
        with np.load(ROOT/'192000.npz') as a,np.load(ROOT/'192000_neutral.npz') as b:
            for key in ('points','meta','angles','xml'):
                np.testing.assert_array_equal(a[key],b[key])
            truth = a['points'][:,[0,2],1,:4]
        counts = json.loads((ROOT/'paired.json').read_text())['counts']
        rows = {k:{} for k in counts}
        with (ROOT/'paired.csv').open() as f:
            for r in csv.DictReader(f):
                i = int(r['seed'])-192000
                a,b = [np.array(ast.literal_eval(r[k])).reshape(-1,2) for k in ['entry','exit']]
                res = assess((a,b,tuple(ast.literal_eval(r['links']))),truth[i])
                self.assertEqual(res,tuple(int(r[k]) for k in ['localized','correct','false_new']))
                self.assertNotIn(i,rows[r['method']])
                rows[r['method']][i] = res
        for k,t in rows.items():
            self.assertEqual(set(t),set(range(500)))
            self.assertEqual(list(counts[k].values()),np.array(list(t.values())).sum(0).tolist())
