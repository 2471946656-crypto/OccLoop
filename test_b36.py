import unittest
from b362 import (ROOT,np,torch,json,restore,route,order,stream,signals,decide,
                  KEYS,CONDITIONS,release)
from b36 import BANKS,load,observe,MODES,NAMES,reliability


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.experts,cls.nets,cls.cal = restore()

    def test_disjoint(self):
        src = set()
        paths = [ROOT/f'{b}_{j}.npz' for b,(n,_) in BANKS.items() for j in range(n//60)]
        for file in paths+[ROOT/f'run{j}.npz' for j in range(12)]:
            with np.load(file) as f:
                for s in f['source']:
                    self.assertNotIn(s,src)
                    src.add(s)

    def test_primary(self):
        for b in (1600000,1700000,1800000):
            data = load(b)
            z,t,p = observe(data,b)
            raw = signals((z,t,p),self.experts)
            pred,c,w = decide(raw,self.nets,self.cal['coeff'])
            one = signals((z[:1],t[:1],p[:1]),self.experts)
            single,_,weight = decide(one,self.nets,self.cal['coeff'])
            np.testing.assert_array_equal(single,pred[:1])
            np.testing.assert_allclose(weight,w[:1],atol=1e-5)
            report = json.loads((ROOT/f'{b}.json').read_text())
            modes = MODES if b!=1800000 else ('ordinary',)
            for m,mode in enumerate(modes):
                ix = np.arange(m,len(pred),len(modes))
                y = data[2][ix]
                stats = report[mode]
                for i,k in enumerate(NAMES):
                    err = pred[ix,i]!=y
                    keep = release(c[ix,i])
                    online = c[ix,i]>=self.cal['cuts'][k]
                    self.assertEqual(keep.sum(),round(.9*len(y)))
                    self.assertEqual(stats[k],dict(matched=(err&keep).sum(),forced=err.sum(),
                                                   wrong=(err&online).sum(),released=online.sum()))
                self.assertEqual(stats['reliability'],reliability(pred[ix],w[ix,1],y))

    def test_causal(self):
        obs,y,s = stream(1)
        raw = signals(obs,self.experts)
        w = decide(raw,self.nets,self.cal['coeff'])[2][:,1]
        weights = route(w)
        for i in range(1,len(w)+1):
            self.assertEqual(route(w[:i])[-1],weights[i-1])
        self.assertEqual(set(order(1,True)),set(order(1)))

    def test_stream(self):
        data = np.genfromtxt(ROOT/'stream.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
        report = json.loads((ROOT/'stream.json').read_text())
        for k in KEYS:
            for condition in ('block','shuffled'):
                r = data[(data['method']==k)&(data['order']==condition)]
                self.assertEqual(len(set(r['seed'])),1200)
                e = r['pred']!=r['truth']
                v = report[condition]['totals'][k]
                self.assertEqual(e.sum(),v['forced'])
                self.assertEqual((e*r['online']).sum(),v['wrong'])
                for mode in CONDITIONS:
                    m = r['mode']==mode
                    self.assertEqual(r['matched'][m].sum(),270)
                    self.assertEqual((e[m]*r['matched'][m]).sum(),report[condition][mode][k])
                if condition=='block':
                    self.assertEqual(e[(r['step']>=25)&(r['step']%25<5)].sum(),v['post_switch'])
                    fixed = dict(zip(r['seed'],r['pred']))
                elif k!='rolling':
                    self.assertEqual(fixed,dict(zip(r['seed'],r['pred'])))
