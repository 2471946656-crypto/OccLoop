import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from recover import Clock,replay,METHODS
from b03 import analyze,SEEDS,GROUPS

BASE=Path(__file__).parent/"recovery"


class RecoveryTests(unittest.TestCase):
    def test_dropout(self):
        c=Clock(0)
        self.assertTrue(np.isnan(c.read(1,np.nan)))
        c.read(2,4)
        self.assertEqual(c.read(10,np.nan),20)
        self.assertTrue(np.isnan(c.read(11,np.nan)))
        self.assertEqual(c.read(12,22),22)

    def test_no_truth(self):
        with ZipFile(BASE/"inputs.zip") as z,tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for file in ["cover.json","encoder.csv"]+[f"{k:03}.png" for k in range(60)]:
                (folder/file).write_bytes(z.read("forward/17024/"+file))
            with (BASE/"frames.csv").open(newline="") as f:
                rows=[r for r in csv.DictReader(f) if r["group"]=="forward" and r["seed"]=="17024"]
            for r,(t,m,pos,status) in zip(rows,replay(folder),strict=True):
                self.assertEqual((t,m,status),(int(r["frame"]),r["method"],r["status"]))
                if pos is not None:
                    np.testing.assert_allclose(pos,[float(r["x"]),float(r["y"])])

    def test_archived_labels(self):
        seen=set()
        with ZipFile(BASE/"inputs.zip") as z,(BASE/"frames.csv").open(newline="") as f:
            self.assertIsNone(z.testzip())
            self.assertEqual(sum(n.endswith(".png") for n in z.namelist()),8640)
            truth={(g,str(s)):list(csv.DictReader(io.StringIO(z.read(f"{g}/{s}/truth.csv").decode())))
                   for g in GROUPS for s in SEEDS}
            for r in csv.DictReader(f):
                k=(r["group"],r["seed"])
                gt=truth[k][int(r["frame"])]
                token=(k,r["method"],r["frame"])
                self.assertNotIn(token,seen)
                seen.add(token)
                if gt["removed"]=="1":
                    expected="ghost" if r["x"] else "absent"
                elif gt["visible_pixels"]=="0":
                    expected="false" if r["x"] else "hold"
                elif not r["x"]:
                    expected="miss"
                else:
                    expected="ok" if sum((float(r[q])-float(gt[q]))**2 for q in "xy")<=9 else "wrong"
                self.assertEqual(expected,r["label"])
        self.assertEqual(len(seen),len(GROUPS)*len(SEEDS)*59*len(METHODS))
        self.assertEqual(analyze(BASE/"frames.csv"),json.loads((BASE/"summary.json").read_text()))
