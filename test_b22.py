import csv
import json
import unittest
import numpy as np
import torch
from b22_audit import audit,TAGS
from b22_model import paths,posterior,allocate
from b22_obs import ROOT,extract,labels
from b222 import banked
from b213 import B,quota
from b22_scene import SPLITS


class Budget(unittest.TestCase):
    def test_no_future(self):
        with np.load(ROOT/'241000.npz') as f:
            x = torch.from_numpy(f['patches'][:12]).float().mean(-1)/255
        a = extract(x)
        z = x.clone()
        z[:,3:] = 0
        b = extract(z)
        torch.testing.assert_close(a['actions'][:,0],b['actions'][:,0])
        np.testing.assert_allclose(posterior(a,22)[:,0],posterior(b,22)[:,0],atol=1e-6)
        i = torch.arange(len(z))
        j = a['actions'][:,0]+3
        z[i,j] = x[i,j]
        c = extract(z)
        torch.testing.assert_close(a['actions'],c['actions'])
        np.testing.assert_allclose(posterior(a,22)[:,:2],posterior(c,22)[:,:2],atol=1e-6)

    def test_splits(self):
        seen = set()
        for s,n,_ in SPLITS:
            self.assertFalse(seen.intersection(range(s,s+n)))
            seen.update(range(s,s+n))
            y,twin = labels(s)
            self.assertEqual(twin.sum(),n//5)
            d = paths(s)
            self.assertEqual(len(y),len(d['actions']))
            self.assertTrue((d['actions'][:,0]!=d['actions'][:,1]).all())

    def test_paths_and_costs(self):
        attrib = json.loads((ROOT/'attribution.json').read_text())
        for tag in TAGS:
            self.assertEqual(audit(tag),attrib[tag])
            prefix = tag[:-6]
            cfg = json.loads((ROOT/f'{prefix}config.json').read_text())
            stats = json.loads((ROOT/f'{tag}.json').read_text())
            s = int(tag[-6:])
            y,twin = labels(s)
            data = paths(s)
            with (ROOT/f'{tag}.csv').open() as f:
                rows = list(csv.DictReader(f))
            for method,metrics in stats['counts'].items():
                r = [v for v in rows if v['method']==method]
                def col(k,dtype=int):
                    return np.array([v[k] for v in r],dtype=dtype)
                np.testing.assert_array_equal(col('seed'),np.arange(s,s+900))
                np.testing.assert_array_equal(col('truth'),y)
                np.testing.assert_array_equal(col('twin'),twin)
                n = col('extra')
                self.assertTrue((n.reshape(-1,B).sum(1)==B).all())
                self.assertTrue(((col('flash1')>=0)==(n>0)).all())
                self.assertTrue(((col('flash2')>=0)==(n>1)).all())
                self.assertTrue((col('flash1')[n==2]!=col('flash2')[n==2]).all())
                c = col('confidence',float)
                if method=='rule':
                    anchor = cfg['rule']
                    np.testing.assert_array_equal(col('guess'),data['rule'].argmax(1).numpy())
                else:
                    mode,key = method[:-2],method[-2:]
                    anchor = cfg[key][mode]
                    np.testing.assert_array_equal(col('threshold95'),c>=.95)
                    if mode=='dynamic':
                        fn = banked if prefix else allocate
                        # Unused stages cannot affect the sequence of actual choices.
                        conf = np.array([[float(v[f'p{j}'] or 0) for j in range(3)] for v in r])
                        for dummy in [0.,1.]:
                            censored = np.where(np.arange(3)>n[:,None],dummy,conf)
                            np.testing.assert_array_equal(fn(censored,cfg['policy'])[0],n)
                    if prefix and mode=='dynamic':
                        self.assertTrue(((n-1).reshape(-1,B).cumsum(1)<=0).all())
                release,must = quota(c,anchor)
                np.testing.assert_array_equal(release,col('accept'))
                np.testing.assert_array_equal(must,col('forced_accept'))
                self.assertTrue((release.reshape(-1,B).sum(1)==15).all())
                bad = col('guess')!=y
                self.assertEqual(metrics['quota'],[450,int(bad[release].sum()),int(twin[release].sum())])
                self.assertEqual(metrics['flash'],np.bincount(n,minlength=3).tolist())
