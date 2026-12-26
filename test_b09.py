import unittest
import json
import csv
from b09 import ROOT, np, methods, read, match, release, labels


class AdaptationTest(unittest.TestCase):
    def test_causal(self):
        data = read(73000)
        with np.load(ROOT/'weights0.npz') as f:
            model = list(f.values()),(.2,.08,1.25),.1
        altered = [d.copy() for d in data]
        for d in altered:
            d[:,13:] = 0
        before,after = methods(data,model),methods(altered,model)
        for name in before:
            np.testing.assert_allclose(before[name][:,:14],after[name][:,:14])
            pred,gap = match(data,before[name])
            other,gap2 = match(altered,after[name])
            np.testing.assert_array_equal(pred[:,:13],other[:,:13])
            np.testing.assert_array_equal(release(gap,40)[:,:13],release(gap2,40)[:,:13])
        np.testing.assert_allclose(before['rnn'][:,:1],0)

    def test_replay(self):
        for tag in ['73000','75000','75000_trim']:
            start = int(tag[:5])
            s = json.loads((ROOT/f'{tag}.json').read_text())
            with np.load(ROOT/f'weights{int(tag.endswith("trim"))}.npz') as f:
                model = list(f.values()),s['config'],s['online_rate']
            test = read(start,tag.endswith('trim'))
            with (ROOT/f'{tag}.csv').open() as f:
                rows = list(csv.DictReader(f))
            for name,bias in methods(test,model).items():
                pred,gap = match(test,bias)
                keep = release(gap,s['cuts'][name])
                self.assertTrue((keep.reshape(-1,10).sum(1)==8).all())
                self.assertEqual(((pred!=labels(start))&keep).sum(),s[name]['wrong'])
                subset = [r for r in rows if r['method']==name]
                for key,val in [('prediction',pred),('release',keep),('truth',labels(start))]:
                    np.testing.assert_array_equal([int(r[key]) for r in subset],val.ravel())
