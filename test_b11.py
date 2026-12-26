import csv
import json
import unittest
from b11 import ROOT, np, read, truth, model, detect, direction, match, release


class Persistence(unittest.TestCase):
    def test_causal(self):
        data = read(97000,True)
        with np.load(ROOT/'weights1.npz') as f:
            w = list(f.values())
        a = model(data[2],w)
        data[2][:,13:] = 0
        b = model(data[2],w)
        for func in (lambda x:x,detect,direction):
            np.testing.assert_allclose(func(a)[:,:14],func(b)[:,:14])

    def test_replay(self):
        for tag in ['93000','95000','95000_repair','97000_repair']:
            start = int(tag[:5])
            repair = tag.endswith('repair')
            data = read(start,repair)
            with np.load(ROOT/f'weights{int(repair)}.npz') as f:
                bias = model(data[2],list(f.values()))
            with np.load(ROOT/f'events{start}.npz') as f:
                end = f['end']
            with np.load(ROOT/f'rgb{start}.npz') as f:
                views = f['exit']
            for i,t in enumerate(end):
                np.testing.assert_array_equal(views[i,0,:t],views[i,1,:t])
                np.testing.assert_array_equal(bias[2*i,:t+1],bias[2*i+1,:t+1])
            pred,gap = match(data,bias)
            s = json.loads((ROOT/f'{tag}.json').read_text())['rnn']
            k = release(gap,s['cut'])
            self.assertTrue((k.reshape(-1,10).sum(1)==8).all())
            self.assertEqual(int(((pred!=truth(start))&k).sum()),s['wrong'])
            with (ROOT/f'{tag}.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['method']=='rnn']
            for key,v in [('prediction',pred),('release',k),('online_state',detect(bias)),
                          ('direction',direction(bias))]:
                np.testing.assert_array_equal([int(r[key]) for r in rows],v.ravel())
