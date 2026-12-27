import unittest
from b13 import ROOT, json, np, read, execute, CONFIG, evidence, targets, memory
from b131 import history
from b132 import audit
from b122 import adapt


class ForgettingTest(unittest.TestCase):
    def test_replay(self):
        for start in [122000,126000]:
            report = json.loads((ROOT/f'{start}.json').read_text())
            data = read(start)
            y,mode,switch = targets(start)
            for k in ['rnn','four']:
                log = execute(data,k,'qwr',CONFIG[k])
                z = evidence(data,log)
                masked = np.where(log['query'][:,:,None,None],data[2],np.nan)
                np.testing.assert_allclose(z,evidence((*data[:2],masked),log))
                np.testing.assert_array_equal(memory(z,'fixed')[0],adapt(z)[0])
                for method in ['fixed','reset','trust']+(['gated','length'] if start==126000 else []):
                    pred,weight,reset,peak,gain = history(z,method)
                    altered = z.copy()
                    altered[:,17:] = 0
                    p,w,r,prior,_ = history(altered,method)
                    for a,b,n in [(p,pred,17),(r,reset,17),(w,weight,18),(prior,peak,18)]:
                        np.testing.assert_array_equal(a[:,:n],b[:,:n])
                    err = (pred!=y)&log['release']
                    self.assertEqual(int(err[1::2][mode!=0].sum()),report[k+'_'+method]['multi']['changed'])
            self.assertEqual(audit(start),json.loads((ROOT/'audit.json').read_text())[str(start)])

    def test_uniform(self):
        _,_,reset,peak,_ = memory(np.zeros((1,40,6)),'trust')
        self.assertFalse(reset.any())
        np.testing.assert_allclose(peak,1/6)
