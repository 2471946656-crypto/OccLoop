"""The offline comparison page must be traceable to the measured pixels and counts."""
from base64 import b64decode
import json
import unittest
import numpy as np
import cv2
from b446_explore import ROOT,SCOPES


class Explore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = (ROOT/'explore.html').read_text(encoding='utf-8')
        cls.d = json.loads(html.split('<script id="results" type="application/json">')[1].split('</script>')[0])
        cls.stats = json.loads((ROOT/'results.json').read_text())

    def test_controls(self):
        self.assertEqual(set(self.d['groups']),set(SCOPES))
        self.assertEqual(set(self.d['methods'][:self.d['main']]),set(self.stats['primary']))
        for key,g in self.d['groups'].items():
            measured = self.stats[key]
            self.assertEqual(g['n'],measured['trials'])
            for k,row in zip(self.d['methods'],g['pool'],strict=True):
                other,model = measured['metrics'][k],measured['metrics']['axis']
                self.assertEqual(g['axis'],[model['errors'],model['persistent']])
                self.assertEqual(row[:5],[other[f] for f in ['errors','persistent','rescue','harm','wrong_to_wrong']])
                self.assertEqual(row[5],row[2]-row[3])
                self.assertEqual(row[5],row[0]-g['axis'][0])
                np.testing.assert_allclose(row[5:8],other['saved'],atol=.00051,rtol=0.)
                p = measured['primary'].get(k,measured['ablation'].get(k,{})).get('holm')
                self.assertEqual(row[8],p)

    def test_raw_examples(self):
        self.assertEqual(len(self.d['cases']),6)
        with np.load(ROOT/'stable.npz',allow_pickle=False) as ref:
            for case in self.d['cases']:
                j,t,r = [case[k] for k in ['flow','row','draw']]
                self.assertTrue(ref['common'][j,t] and ref['ok'][j,t,r])
                self.assertEqual(ref['axis'][j,t,r],case['exit'])
                self.assertEqual(ref['anisodp'][j,t,r],case['initial'])
                self.assertEqual(ref['truth'][j,t],case['label'])
                with np.load(ROOT/f'run{j:03d}.npz',allow_pickle=False) as f:
                    self.assertEqual(case['seed'],f['seed'][t])
                    for raw,pair in zip(f['frames'][t,[*range(5),10,11+r,*range(5,10)]],case['frames'],strict=True):
                        for v,png in zip(raw,pair,strict=True):
                            x = np.frombuffer(b64decode(png.split(',')[1]),dtype=np.uint8)
                            np.testing.assert_array_equal(cv2.imdecode(x,cv2.IMREAD_GRAYSCALE),v)


if __name__=='__main__':
    unittest.main()
