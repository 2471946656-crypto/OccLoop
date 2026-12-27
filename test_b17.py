import unittest
from b17_eval import *
from b17_net import Memory,objective


class OpenSet(unittest.TestCase):
    def test_partial(self):
        self.assertEqual(assign(np.array([[3,2],[2,-4]])),(1,0))
        self.assertEqual(assign(np.empty((2,0))),(-1,-1))
        self.assertEqual(assign(np.array([[-1,0]])),(-1,))
        self.assertEqual(assign(np.empty((0,0))),())

    def test_replacement(self):
        t = np.full((2,5,2),-1.)
        t[0,0] = t[1,4] = [12,30]
        a = np.array([[12,30]])
        self.assertEqual(assess((a,a,(0,)),t),(1,0,1))
        self.assertEqual(assess((a,a,(-1,)),t),(1,1,0))
        self.assertEqual(assess((a+6,a,(-1,)),t),(0,0,0))

    def test_gradient(self):
        x,y = load(172000)
        torch.manual_seed(8)
        net = Memory()
        objective(net,tensor(x[:4]),torch.from_numpy(y[:4])).backward()
        self.assertGreater(net.out.weight.grad[0].abs().sum().item(),0)
        self.assertGreater(net.out.weight.grad[1:].abs().sum().item(),0)

    def test_memory_is_causal(self):
        x,y = load(172000)
        before = x[:6].copy()
        after = before.copy()
        after[:,1] = 0
        model = restore()
        for a,b in zip(neural(model,before),neural(model,after)):
            np.testing.assert_allclose(a[0],b[0],atol=1e-6)

    def test_traces(self):

        for prefix,n in [('',2),('extra',4),('hard',5),('cal',6)]:
            for s in range(173000,173000+n*1000,1000):
                self.check_trace(prefix,s)

    def check_trace(self,prefix,s):
        import ast
        with np.load(ROOT/f'{s}.npz') as f:
            frames = f['frames']
            self.assertTrue((frames[:,2:4]==frames[:1,2:4]).all())
            truth = f['centers']
        stats = json.loads((ROOT/f'{prefix}{s}.json').read_text())
        with (ROOT/f'{prefix}{s}.csv').open() as f:
            rows = list(csv.DictReader(f))
        for k in stats:
            sub = [r for r in rows if r['method']==k]
            self.assertEqual(sorted(int(r["seed"]) for r in sub),list(range(s,s+500)))
            for r in sub:
                a,b = [np.array(ast.literal_eval(r[name])).reshape(-1,2)
                       for name in ['entry_xy','exit_xy']]
                links = tuple(ast.literal_eval(r['links']))
                correct = assess((a,b,links),truth[int(r['seed'])-s])
                self.assertEqual(correct,tuple(int(r[name]) for name in ['localized','correct','false_new']))
            self.assertEqual(sum(int(r['correct']) for r in sub),stats[k]['correct'])
