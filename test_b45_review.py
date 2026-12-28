"""Checks for the offline B45 replay and agreement with the full sensor bank."""
from io import BytesIO
from pathlib import Path
import hashlib
import json
import posixpath
import re
import unittest
from zipfile import ZipFile
import numpy as np

from b45_review import get_data, demo, replay


class Portable(unittest.TestCase):
    path = Path(__file__).resolve().parent / 'b45' / 'OccLoop-B45-CPU.zip'

    def test_package_links_and_checksums(self):
        with ZipFile(self.path) as src:
            self.assertIsNone(src.testzip())
            checks = {line[66:]:line[:64] for line in src.read('SHA256SUMS').decode().splitlines()}
            self.assertEqual(set(checks) | {'SHA256SUMS'}, set(src.namelist()))
            for name, sha in checks.items():
                raw = src.read(name)
                self.assertEqual(sha, hashlib.sha256(raw).hexdigest(), name)
                if name.endswith('.md'):
                    for link in re.findall(r'\]\(([^()\s]+)\)', raw.decode()):
                        if link.startswith(('https://', '#')):
                            continue
                        member = posixpath.normpath(posixpath.join(posixpath.dirname(name),link.split('#')[0]))
                        self.assertIn(member,checks,(name,link))
                if name.endswith('.py'):
                    code = (self.path.parent.parent/name).read_bytes().replace(b'\r\n', b'\n')
                    self.assertEqual(code,raw,name)

    def test_replay_from_anonymous_centers(self):
        with ZipFile(self.path) as src:
            with np.load(BytesIO(src.read('centers.npz')),allow_pickle=False) as f:
                small = {k:f[k] for k in f.files}
        bank = get_data()
        self.assertEqual(set(small),set(bank))
        for name in bank:
            np.testing.assert_array_equal(small[name],bank[name])
        ex = demo(small)
        self.assertEqual(ex['case']['naive']['predicted'], [1,0,2])
        self.assertEqual(ex['case']['high']['predicted'], [0,2,1])
        full = json.loads((self.path.parent/'clock'/'results.json').read_text(encoding='utf8'))
        record = replay(small)
        for law in ('U','F'):
            for tag,src in [('naive','naive'),('-0.030','minus'),('+0.000','central'),('+0.030','plus')]:
                ref = full[law][src]['released']
                errors, stops = ref['pred']['wrong'], ref['pred']['abstain']
                self.assertEqual(record[law][tag],dict(carriers=ref['carriers'],
                                  correct=ref['events']-errors-stops,wrong=errors,abstained=stops))
