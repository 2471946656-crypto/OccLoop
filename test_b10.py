import csv
import json
import unittest
from b10 import ROOT, NAMES, np, read, forecast, match, release, truth


class TestB10(unittest.TestCase):
    def test_prefix(self):
        for name in NAMES:
            data = read(84000,name.startswith(('repair','spread')),name.startswith('spread'))
            bias,_,roll = forecast(data,name)
            pred,gap = match(data[0],bias)
            for a in (*data[0],data[1]):
                a[:,17:] = 0
            other,_,roll2 = forecast(data,name)
            np.testing.assert_allclose(bias[:,:18],other[:,:18])
            np.testing.assert_array_equal(roll[:,:17],roll2[:,:17])
            p,g = match(data[0],other)
            np.testing.assert_array_equal(p[:,:17],pred[:,:17])
            np.testing.assert_array_equal(release(g,23)[:,:17],release(gap,23)[:,:17])

    def test_logs(self):
        for tag,start in [('primary',81000),('stress',84000)]:
            with (ROOT/f'{tag}.csv').open() as f:
                rows = list(csv.DictReader(f))
            stats = json.loads((ROOT/f'{tag}.json').read_text())
            y = truth(start)
            event = np.load(ROOT/f'events{start}.npy')
            for name in NAMES:
                s = stats[name]
                data = read(start,name.startswith(('repair','spread')),name.startswith('spread'))
                bias,alarm,roll = forecast(data,name)
                pred,gap = match(data[0],bias)
                keep = release(gap,s['cut'])
                self.assertTrue((keep.reshape(-1,10).sum(1)==8).all())
                self.assertEqual(int(((pred!=y)&keep).sum()),s['wrong'])
                self.assertEqual(int(roll.sum()),s['rolls'])
                sample = [r for r in rows if r['method']==name]
                for key,val in [('pred',pred),('release',keep),('event',event),('truth',y),
                                ('alarm',alarm),('rollback',roll)]:
                    np.testing.assert_array_equal([int(r[key]) for r in sample],val.ravel())
