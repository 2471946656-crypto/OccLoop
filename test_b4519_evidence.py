"""Read-only checks on the public B45.19a examples and analytical claims."""
import json
from base64 import b64encode
import unittest
import numpy as np
from b4518_core import load, same, digest
from b4519_design import HERE
from b4519_live import replay
from b4519_view import png, read_png
from b4519_witness import counts, certificate


class EvidenceTests(unittest.TestCase):
    def test_sparse_view_retains_grayscale(self):
        gray = np.arange(19200).reshape(120, 160).astype('u1')
        uri = 'data:image/png;base64,'+b64encode(png(gray)).decode('ascii')
        same(read_png(uri), gray)

    def test_symbol_counts_and_bounds(self):
        self.assertEqual(counts(), 10)
        info = json.loads((HERE/'stream.json').read_bytes())
        self.assertEqual(info['lock'], digest(HERE/'bound.json'))
        for key in ('lower', 'tied', 'ambiguous'):
            self.assertEqual(info['comparisons_'+key], 4800)
            self.assertEqual(info['differences_'+key], 0)
        self.assertEqual(certificate(info['support'].copy()), info['support'])

    def test_six_shared_before_opposite_identities(self):
        one, two = (load(HERE/('example_'+tag+'.npz')) for tag in 'FC')
        same(one['gray'][:6], two['gray'][:6])
        meta = json.loads((HERE/'witness.json').read_bytes())['example']
        self.assertNotEqual(meta[0]['truth'], meta[1]['truth'])
        for sample, expected in zip((one, two), meta, strict=True):
            result = replay(sample, 0)
            self.assertEqual(result['answer']['forced']['J'], expected['forced'])
            self.assertAlmostEqual(result['signals']['J_preference'], expected['preference'])

    def test_changed_sixth_pair(self):
        d, c = (load(HERE/('shift_'+tag+'.npz')) for tag in 'DC')
        meta = json.loads((HERE/'shift_example.json').read_bytes())
        for k in ('times', 'hom', 'width', 'polarity'):
            same(d[k], c[k])
        changed = np.count_nonzero(d['gray'] != c['gray'], axis=(1, 2, 3))
        same(np.flatnonzero(changed), [5])
        self.assertEqual(changed[5], meta['changed_pixels_in_pair_six'])
        self.assertEqual(meta['C']['truth'], meta['D']['truth'])
        for name, sample in [('D', d), ('C', c)]:
            result = replay(sample, 1)
            self.assertEqual(result['clock'], '034')
            self.assertEqual(result['answer']['forced']['J'], meta[name]['J'])
            self.assertAlmostEqual(result['signals']['J_preference'], meta[name]['J_preference'])
        self.assertEqual(meta['D']['truth'], meta['D']['J'])
        self.assertNotEqual(meta['C']['truth'], meta['C']['J'])
        self.assertGreaterEqual(meta['C']['J_preference'], .95)


if __name__ == '__main__':
    unittest.main()
