import unittest
from b34 import ROOT, json, np, torch, sensor, load, predict, memory, Gate, NAMES, calibrate


class BlindReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = memory()
        cls.gate = Gate()
        cls.gate.load_state_dict(torch.load(ROOT/'gate.pt',weights_only=True))
        cls.gate.eval()
        cls.cuts = np.array(json.loads((ROOT/'cuts.json').read_text()))

    def test_scene_local(self):
        z,x,_ = load(490000)
        t,p = sensor(x,2,490000,True)
        a,b,w = predict(self.net,self.gate,z,t,p)
        for j in [0,70,599]:
            ix = slice(j,j+1)
            r,c,v = predict(self.net,self.gate,z[ix],t[ix],p[ix])
            np.testing.assert_array_equal(r,a[ix])
            np.testing.assert_allclose(c,b[ix],rtol=1e-4,atol=1e-5)
            np.testing.assert_array_equal(c>=self.cuts[2],b[ix]>=self.cuts[2])

    def test_loss(self):
        _,x,_ = load(480000)
        t,p = sensor(x,2,480000)
        masked = np.full_like(x,np.nan)
        ix = np.arange(len(x))[:,None],t
        masked[ix] = x[ix]
        np.testing.assert_array_equal(sensor(masked,2,480000)[1],p)
        for row in t:
            self.assertEqual(np.diff(np.setdiff1d(np.arange(0,9,2),row)).item(),2)

    def test_reports(self):
        for base in (480000,490000):
            report = json.loads((ROOT/f'{base}.json').read_text())
            rows = np.genfromtxt(ROOT/f'{base}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            for lost in range(3):
                for j,name in enumerate(NAMES):
                    r = rows[(rows['lost']==lost)&(rows['method']==name)]
                    self.assertEqual(len(set(r['seed'])),600)
                    keep = r['confidence']>=self.cuts[lost,j]
                    np.testing.assert_array_equal(keep,r['released'])
                    s = report[str(lost)][name]
                    self.assertEqual(keep.sum(),s['released'])
                    self.assertEqual(((r['pred']!=r['truth'])&keep).sum(),s['wrong'])

    def test_transfer_replay(self):
        orig = json.loads((ROOT/'490000.json').read_text())['2']
        paired = json.loads((ROOT/'paired.json').read_text())['111']
        for name in NAMES:
            self.assertEqual(paired[name],[orig[name][k] for k in ('wrong','released','forced')])
