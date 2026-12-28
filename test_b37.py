import unittest
from b37 import (np,json,ROOT,RUNS,NAMES,SCENES,episodes,observations,filter_trust,
                 temporal,restore,signals,torch,events)
from b372 import EXTRA,use_history


class Replay(unittest.TestCase):
    def test_sources(self):
        sources = set()
        for j in list(range(RUNS))+list(EXTRA):
            with np.load(ROOT/f'run{j}.npz') as f:
                for s in f['source']:
                    self.assertNotIn(s,sources)
                    sources.add(s)
                d,v,a = f['limits'].T
                self.assertTrue(np.all((d>.120)&(v<1.65)&(a<8)))
                u,b,g,c,r = episodes(j)
                for order in (np.r_[u,b],c,r):
                    np.testing.assert_array_equal(np.sort(order),np.arange(80))
                np.testing.assert_array_equal(g,np.arange(80,160))
                self.assertTrue((np.diff(f['mix'][g])*(-1)**j>=0).all())
        self.assertEqual(len(sources),5760)

    def test_causal(self):
        torch.set_num_threads(2)
        experts,nets,cal = restore()
        obs,y,seed,mix = observations(0)
        idx = episodes(0)[-1]
        raw = signals(tuple(x[idx] for x in obs),experts)
        pred,c,trace = temporal(raw,nets,cal['coeff'])
        w = trace[:,0]
        for n in (1,4,9,13,29,60):
            head = signals(tuple(x[idx[:n]] for x in obs),experts)
            q,_,a = temporal(head,nets,cal['coeff'])
            np.testing.assert_array_equal(pred[:n],q)
            np.testing.assert_allclose(trace[:n],a,atol=1e-5)
            np.testing.assert_array_equal(use_history(w)[0][:n],use_history(w[:n])[0])

    def test_matching(self):
        m = np.r_[np.zeros(20),np.ones(20)]
        alarms = np.zeros(40)
        alarms[[20,21,22]] = [1,-1,-1]
        self.assertEqual(events('abrupt',m,alarms),(1,3,[1]))
        self.assertFalse(filter_trust(np.full(80,.95))[:,-1].any())
        trace = np.genfromtxt(ROOT/'trace.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
        results = json.loads((ROOT/'results.json').read_text())
        for scene in SCENES:
            a = trace[trace['scene']==scene]
            expected = emitted = hits = 0
            for j in range(RUNS):
                row = a[a['run']==j]
                e,n,d = events(scene,row['mix'],row['alarm'])
                expected += e
                emitted += n
                hits += len(d)
            self.assertEqual([expected,emitted,hits],[results[scene]['detector'][k] for k in ('expected','alarms','hits')])

    def test_reports(self):
        for file,result in [('decisions','results'),('follow','follow')]:
            data = np.genfromtxt(ROOT/f'{file}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            report = json.loads((ROOT/f'{result}.json').read_text())
            for scene in (*SCENES,'stable'):
                group = data[np.isin(data['scene'],SCENES[:2] if scene=='stable' else [scene])]
                for key in (*NAMES,'b372') if file=='follow' else NAMES:
                    r = group[group['method']==key]
                    err = r['pred']!=r['truth']
                    self.assertEqual(len(set(r['seed'])),len(err))
                    self.assertEqual(r['matched'].sum(),round(.9*len(r)))
                    self.assertEqual(err.sum(),report[scene][key]['errors'])
                    self.assertEqual((err*r['matched']).sum(),report[scene][key]['wrong90'])
