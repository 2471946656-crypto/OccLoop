import unittest
from b08 import np, ROOT, csv, json, options, scores, stream, P


class StreamingAudit(unittest.TestCase):
    def test_censored_replay(self):
        for tag in ['62000','63000','63000_trim']:
            start = int(tag[:5])
            trim = tag.endswith('trim')
            stats = json.loads((ROOT/f'{tag}.json').read_text())
            with np.load(ROOT/f'{start}.npz') as f:
                frames,roi,truth = f['frames'],f['roi'],f['truth']
            ref = np.stack([frames[:,1,y-2:y+2,x-2:x+2].mean((1,2))
                            for x,y in roi[0,1]],1)
            with np.load(ROOT/f'sensor{start}.npz') as f:
                obs,probe = f['rgb'].astype(float),f['probe']
            with np.load(ROOT/f'weights{int(trim)}.npz') as f:
                weights = list(f.values())
            with (ROOT/f'{tag}.csv').open() as f:
                rows = list(csv.DictReader(f))
            hidden = obs.copy()
            hidden[:,1:] = 0
            dummy = np.zeros(len(ref),int)
            first = options((ref,hidden,probe,dummy),trim)
            for method,s in stats.items():
                if not isinstance(s,dict):
                    continue
                g,_ = scores(first,weights,method)
                a = stream(g,np.zeros_like(first[1][:,:,0]),*s['cuts'])[0].astype(int)
                idx = np.arange(len(a))
                exposed = hidden.copy()
                exposed[idx,a] = obs[idx,a]
                second = options((ref,exposed,probe,dummy),trim)
                _,r = scores(second,weights,method)
                _,k,risk = stream(g,r,*s['cuts'])
                pred = second[1][idx,a].argmax(1)
                expected = [row for row in rows if row['method']==method]
                for name,v in zip(['query','release','risk','prediction'],[a,k,risk,pred]):
                    np.testing.assert_allclose([float(row[name]) for row in expected],v)
                self.assertTrue(((a!=0).reshape(-1,10).sum(1)==5).all())
                self.assertTrue((k.reshape(-1,10).sum(1)==8).all())
                fail = (truth!=P[pred]).any(1)
                self.assertEqual(int(fail@k),s['wrong'])
                self.assertAlmostEqual(((fail-risk)**2).mean(),s['brier'])

    def test_no_future_read(self):
        g = np.random.default_rng(17)
        x,r = g.random((30,2)),g.random((30,3))
        before = stream(x,r,.5,.5)
        x[14:],r[14:] = 0,1
        np.testing.assert_array_equal(before[:,:14],stream(x,r,.5,.5)[:,:14])
