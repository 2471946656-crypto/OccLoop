import unittest
import json
import numpy as np
import torch
from b23_model import data, truth, restore, estimate, TRAIN, DEV, TEST, ROOT
from b23_bank import FOLLOW
from b23_audit import audit


class Replay(unittest.TestCase):
    def test_prefix(self):
        d = data(TEST[:1])
        net = restore(23)
        self.assertEqual(sum(p.numel() for p in net.parameters()),2597)
        for j in (0,1):
            changed = {k:v.clone() for k,v in d.items()}
            changed['out'].fill_(float('nan'))
            changed['action'][:,1] = -1
            if not j:
                changed['extra'].fill_(float('nan'))
                changed['pre'][:,1].fill_(float('nan'))
                changed['action'][:,0] = -1
            torch.testing.assert_close(estimate(net,d,j),estimate(net,changed,j))

    def test_splits(self):
        splits = TRAIN+DEV+TEST+FOLLOW
        self.assertEqual(len({s+i for s in splits for i in range(900)}),10800)
        for s in TEST+FOLLOW:
            y,t = truth([s])
            self.assertEqual(int(t.sum()),180)
            self.assertEqual(set(y.tolist()),set(range(6)))

    def test_actions(self):
        results = json.loads((ROOT/'within.json').read_text())
        for s in TEST:
            self.assertEqual(audit(s),results[str(s)])

    def test_budget_and_replay(self):
        for s in FOLLOW:
            d = data([s])
            y,t = truth([s])
            log = np.genfromtxt(ROOT/f'bank{s}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            for k in np.unique(log['method']):
                a = log[log['method']==k]
                np.testing.assert_array_equal(a['seed'],s+np.arange(900))
                np.testing.assert_array_equal(a['truth'],y.numpy())
                np.testing.assert_array_equal(a['twin'],t.numpy())
                count = a['extra']
                balance = (1-count).reshape(-1,30).cumsum(1)
                self.assertTrue((balance>=0).all() and (balance[:,-1]==0).all())
                self.assertTrue((a['release'].reshape(-1,30).sum(1)==15).all())
                np.testing.assert_array_equal(a['first'],np.where(count,d['action'][:,0].numpy(),-1))
                two = count==2
                self.assertTrue((a['second'][two]!=a['first'][two]).all())
                self.assertTrue(np.isin(a['second'][two],np.arange(4)).all())
                g = d['pre'].numpy()[np.arange(900),np.minimum(count,1)].argmax(1)
                use = two & (a['retain']==0)
                g[use] = d['out'].numpy()[use,1,a['second'][use]].argmax(1)
                np.testing.assert_array_equal(a['guess'],g)
