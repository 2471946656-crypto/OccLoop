import unittest
from b07 import ROOT, csv, json, np, sample, analytic, design, update, OWNER


class Audit(unittest.TestCase):
    def test_replay(self):
        for start in range(10000,60000,10000):
            with np.load(ROOT/f'{start}.npz') as f:
                for expected,stored in zip(sample(start),f.values()):
                    np.testing.assert_array_equal(stored[0],expected)

    def test_release(self):
        for path in ROOT.glob('*.csv'):
            stats = json.loads(path.with_suffix('.json').read_text())
            groups = {}
            with path.open() as f:
                for row in csv.DictReader(f):
                    self.assertIn(int(row['query']),range(3))
                    groups.setdefault(row['method'],[]).append(row)
            for name,rows in groups.items():
                self.assertEqual(len(rows),3000)
                self.assertEqual(len(set(r['seed'] for r in rows)),3000)
                ordered = sorted(rows,key=lambda r:-float(r['confidence']))
                self.assertEqual([int(r['release80']) for r in ordered],[1]*2400+[0]*600)
                for k,count in zip([1500,2400,3000],stats[name]):
                    self.assertEqual(sum(r['prediction']!=r['truth'] for r in ordered[:k]),count)

    def test_identical(self):
        p = np.full((1,6),1/6)
        r = np.zeros((1,3,4,4))
        np.testing.assert_allclose(update(p,r,r[:,0],np.array([0])),p)
        np.testing.assert_allclose(analytic(p),.5)
        np.testing.assert_allclose(design(p,r),0,atol=1e-12)

    def test_query(self):
        p = np.array([[.5,.5,0,0,0,0]])
        np.testing.assert_allclose(analytic(p),[[.5,1,1]])
        self.assertEqual(OWNER[0,0],OWNER[1,0])
