"""Checks for the B45.18 isolated public checkout helper."""
import unittest
from b4518_checkout import LEGACY, ROOT, fingerprint, restore


class Checkout(unittest.TestCase):
    def test_preimage(self):
        p = next(iter(LEGACY))
        expected = b'line 1\nline 2\r\n'
        pub = expected.replace(b'\r\n', b'\n')
        h = fingerprint(expected)
        self.assertEqual(restore(p, pub, h), expected)
        self.assertEqual(restore(p, expected, h), expected)
        with self.assertRaises(ValueError):
            restore(p, pub+b'\n', h)
        with self.assertRaises(ValueError):
            restore('b4518_core.py', pub, h)
        with self.assertRaises(ValueError):
            restore(p, pub.replace(b'1', b'9'), h)

    def test_frozen_sources(self):
        import json
        cfg = json.loads((ROOT/'b45/timing/setup.json').read_bytes())
        self.assertEqual(len(LEGACY), 11)
        for name in LEGACY:
            src = (ROOT/name).read_bytes()
            lf = src.replace(b'\r\n', b'\n')
            result = restore(name, lf, cfg['frozen'][name])
            self.assertEqual(lf[:-1]+b'\r\n', result)
            self.assertEqual(result.count(b'\r'), 1)


if __name__ == '__main__':
    unittest.main()
