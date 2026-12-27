"""Audit stored outcomes without repeating model evaluation or rendering."""
import ast
import csv
import json
import unittest
import numpy as np
import torch
from b21_scene import ROOT,SPLITS,crop
from b20_net import PERM
from b21_model import observed,load
from b213 import quota,B


class ActiveLight(unittest.TestCase):
    def test_banks(self):
        used = set()
        for s,n in SPLITS:
            self.assertFalse(used.intersection(range(s,s+n)))
            used.update(range(s,s+n))
            with np.load(ROOT/f'{s}.npz') as f:
                self.assertEqual(int(f['twins'].sum()),n//5)
                np.testing.assert_array_equal(np.sort(f['perm'],1),np.tile(np.arange(3),(n,1)))
                self.assertEqual(f['lights'].shape,(7,3))
                for sl in (slice(0,1),slice(-1,None)):
                    np.testing.assert_array_equal(crop(f['frames'][sl],f['quads']),f['patches'][sl])

    def test_budget(self):
        x = load(231000)[0][:12]
        a = torch.arange(12)%4
        chosen = observed(x,a)
        self.assertEqual(chosen.shape,(12,2,3,4,12,12))
        fake = x.clone()
        fake[:,3:] = -999
        fake[torch.arange(12),3+a] = x[torch.arange(12),3+a]
        torch.testing.assert_close(observed(fake,a),chosen)
        for i in range(12):
            torch.testing.assert_close(chosen[i,1,:,2:],x[i,3+a[i]])

    def test_quota_causal(self):
        rng = np.random.default_rng(33)
        scores = rng.random(3*B)
        anchor = np.arange(1,9)/9
        accepted,forced = quota(scores,anchor)
        self.assertTrue((accepted.reshape(-1,B).sum(1)==B//2).all())
        for i in [1,9,17,29,30,59,63,81]:
            z = scores.copy()
            z[i:] = rng.random(len(z)-i)
            p,q = quota(z,anchor)
            np.testing.assert_array_equal(accepted[:i],p[:i])
            np.testing.assert_array_equal(forced[:i],q[:i])

    def test_traces(self):
        anchors = json.loads((ROOT/'quota.json').read_text())['anchors']
        for prefix,sets in [('',[232000,233000]),('next',[234000,235000,236000]),
                            ('quota',[237000,238000,239000])]:
            for s in sets:
                with np.load(ROOT/f'{s}.npz') as f:
                    p,t = f['perm'],f['twins']
                out = json.loads((ROOT/f'{prefix}{s}.json').read_text())
                methods = {k:[] for k in out['counts']}
                with (ROOT/f'{prefix}{s}.csv').open() as f:
                    for row in csv.DictReader(f):
                        methods[row['method']].append(row)
                for k,rows in methods.items():
                    stats = out['counts'][k]
                    def col(key,kind=int):
                        return np.array([kind(r[key]) for r in rows])
                    np.testing.assert_array_equal(col('seed'),np.arange(s,s+len(p)))
                    np.testing.assert_array_equal(col('twin'),t)
                    np.testing.assert_array_equal(PERM[col('truth')],p)
                    scores = np.array([ast.literal_eval(r['scores']) for r in rows])
                    np.testing.assert_array_equal(scores.argmax(1),col('guess'))
                    np.testing.assert_array_equal(np.bincount(col('action'),minlength=4),stats['actions'])
                    bad = col('guess')!=col('truth')
                    conf = col('confidence',float)
                    rank = np.argsort(-conf,kind='stable').argsort()
                    if prefix=='quota':
                        pick = col('release',boolint)
                        forced = col('forced',boolint)
                        self.assertTrue((pick.reshape(-1,B).sum(1)==B//2).all())
                        # Check each choice using only past observed scores and remaining slots.
                        for j in range(len(rows)):
                            start = j-j%B
                            slots = B//2-pick[start:j].sum()
                            remain = B-j%B
                            self.assertEqual(forced[j],slots==remain)
                            if slots in [0,remain]:
                                self.assertEqual(pick[j],slots==remain)
                            else:
                                prev = sorted(anchors[k]+conf[start:j].tolist())
                                q = (1-slots/remain)*(len(prev)-1)
                                i = int(q)
                                self.assertEqual(pick[j],conf[j]>prev[i]+(q-i)*(prev[i+1]-prev[i]))
                        self.assertEqual(stats['wrong'],bad[pick].sum())
                        self.assertEqual(stats['offline'],bad[rank<len(p)//2].sum())
                        self.assertEqual(stats['twins'],t[pick].sum())
                        self.assertEqual(stats['forced_wrong'],bad[forced].sum())
                    else:
                        for i,rate in enumerate([.5,.75,1.]):
                            chosen = rank<int(len(rows)*rate)
                            if i<2:
                                np.testing.assert_array_equal(chosen,col(['half','three_quarters'][i]))
                            self.assertEqual(stats['rates'][i],[chosen.sum(),bad[chosen].sum(),t[chosen].sum()])
                        online = col('online',boolint)
                        self.assertEqual(stats['online'],[online.sum(),bad[online].sum(),t[online].sum()])


def boolint(v):
    return bool(int(v))
