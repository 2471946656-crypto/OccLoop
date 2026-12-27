import unittest
from b15 import ROOT,load,np,json,csv,gradient,encode,scores,P


class VisualMemory(unittest.TestCase):
    def test_gradient(self):
        x,y = load(152000)
        g = np.random.default_rng(47)
        w = [g.normal(0,.3,size=s) for s in [(4,8),(8,2)]]
        def f():
            return gradient(w,x[:6].astype(float),y[:6],[1,1])
        _,grad = f()
        for k,i,j in [(0,1,3),(1,4,0),(1,2,1)]:
            w[k][i,j] += 1e-6
            high = f()[0]
            w[k][i,j] -= 2e-6
            low = f()[0]
            w[k][i,j] += 1e-6
            self.assertAlmostEqual((high-low)/2e-6,grad[k][i,j],places=5)

    def test_hidden_and_crop(self):
        grid = np.load(ROOT/'grid.npy')
        for seed in range(150000,159000,1000):
            if seed==151000:
                continue
            batch = seed>=155000
            with np.load(ROOT/(('batch' if batch else '')+str(seed)+'.npz')) as f:
                frames = f['examples'] if batch else f['frames']
            self.assertTrue(np.all(frames[:,2:4]==frames[:1,2:4]))
            x,_ = load(seed)
            for t,v,j in np.ndindex(2,2,3):
                u,r = grid[t,v,j].reshape(36,2).T
                np.testing.assert_array_equal(x[:3,t,j,:,v]*64+128,frames[:3,4*t+v,r,u])

    def test_decisions(self):
        for start in [153000,154000,157000,158000]:
            key = 'learned' if start<155000 else 'select'
            x,y = load(start)
            with np.load(ROOT/f'{key}.npz') as f:
                w = list(f.values())
            d,c = encode(w,x[:,0],1)
            with np.load(ROOT/f'memory{start}.npz') as f:
                np.testing.assert_allclose(f['memory'],d,atol=1e-6)
                np.testing.assert_allclose(f['write'],c[3],atol=1e-6)
            pred = scores(d,encode(w,x[:,1],1)[0])[0].argmax(1)
            with (ROOT/f'{start}.csv').open() as f:
                rows = list(csv.DictReader(f))
            np.testing.assert_array_equal(pred,[int(r[key]) for r in rows])
            stats = json.loads((ROOT/f'{start}.json').read_text())
            for name,entry in stats.items():
                a = np.array([int(r[name]) for r in rows])
                self.assertEqual(int((a!=y).sum()),entry['errors'])
                self.assertEqual(int((P[a]!=P[y]).sum()),entry['part_errors'])
