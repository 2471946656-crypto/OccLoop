"""Paired feasibility, sampled optics, and full causal replay for the post-test audit."""
import json
import unittest
import numpy as np
import torch
from b446_intervention import (IDS,ROOT,OUT,LEVELS,file,modified,optical,path,shard,evaluate)
from b446_mechanism import report,flow,verify,restore,NAMES
from b446_audit import SPLITS,audit


class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        with np.load(ROOT/'policy.npz') as f:
            cls.d = {k:f[k] for k in f.files}

    def test_archive(self):
        verify(self.d)
        result = report(self.d)
        self.assertEqual(json.loads((ROOT/'results.json').read_text()),json.loads(json.dumps(result)))
        for key,ids in [('spread',slice(0,24)),('fork',slice(24,None))]:
            r = result[key]
            mask = self.d['common'][ids]&self.d['feasible'][ids].all(1)
            self.assertEqual(r['scenes'],int(mask.sum()))
            truth = self.d['truth'][ids][mask,None]
            for i,level in enumerate(LEVELS):
                for k in (*NAMES,'anisodp'):
                    errors = self.d[k][ids,i][mask]!=truth
                    rec = r[str(level)][k]
                    self.assertEqual(rec['errors'],int(errors.sum()))
                    self.assertEqual(rec['persistent'],int(errors.all(1).sum()))
                    self.assertEqual(rec['saved'][0],rec['rescued']-rec['harmed'])

    def test_intervention_and_pixels(self):
        with np.load(OUT/'design.npz') as f:
            h = f['hom']
        for n,j in enumerate(IDS):
            i = (j*37+9)%80
            with np.load(file(j)) as f,np.load(shard(j)) as g:
                for k in ['seed','truth','common','feasible']:
                    np.testing.assert_array_equal(g[k],self.d[k][n])
                np.testing.assert_array_equal(g['levels'],LEVELS)
                np.testing.assert_array_equal(f['restored'],g['restored'][0])
                seed,p,y,old = f['seed'][i],f['params'][i],f['truth'][i],f['frames'][i]
                for idx,level in enumerate(LEVELS):
                    q = modified(p,j,level)
                    ref = p.copy()
                    ref[12 if j<48 else 15] *= level
                    np.testing.assert_array_equal(q,ref)
                    bnd,ok = evaluate(q,y)
                    self.assertEqual(ok,g['feasible'][idx,i])
                    np.testing.assert_allclose(bnd,g['bounds'][idx,i])
                    *_,frames,z = optical(seed,q,y,h,path)
                    np.testing.assert_array_equal(frames[:10],old[:10])
                    np.testing.assert_array_equal(frames[10:],old[10:] if idx==0 else g['inner'][idx-1,i])
                    np.testing.assert_array_equal(z,g['restored'][idx,i])

    def test_audit(self):
        original = json.loads((OUT/'audit.json').read_text())
        with np.load(OUT/'stable.npz') as f:
            b = {k:f[k] for k in ['truth','common','ok','axis','anisodp','outcomes','offers','offers16','cubic']}
        for key,ids in SPLITS.items():
            self.assertEqual(audit(b,ids),original[key])

    def test_replay(self):
        model = restore('axis')
        for n,j in enumerate(IDS):
            new = flow(j,model)
            self.assertEqual(set(new),set(self.d))
            for k in new:
                np.testing.assert_array_equal(new[k],self.d[k][n],err_msg=f'{j} {k}')


if __name__=='__main__':
    unittest.main()
