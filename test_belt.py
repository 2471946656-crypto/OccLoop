"""Cross-check published counts and replay an archived sequence per condition."""
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from belt import inspect


class BeltArchive(unittest.TestCase):
    def test_replay(self):
        root=Path(__file__).parent/"data"
        summary=json.loads((root/"belt-summary.json").read_text())
        with ZipFile(root/"belt.zip") as z:
            self.assertEqual(summary,json.loads(z.read("summary.json")))
            rows=list(csv.DictReader(io.StringIO(z.read("predictions.csv").decode())))
            self.assertEqual(len(rows),4*16*51*7)
            for mode,stats in summary.items():
                for method,counts in stats.items():
                    group=[r for r in rows if r["mode"]==mode and r["method"]==method]
                    self.assertEqual(len(group),16*51)
                    for k,n in counts.items():
                        self.assertEqual(n,sum(r["outcome"]==k for r in group))
                with tempfile.TemporaryDirectory() as tmp:
                    folder=Path(tmp)
                    for name in ["encoder.csv"]+[f"{t:03}.png" for t in range(52)]:
                        (folder/name).write_bytes(z.read(f"{mode}/200/{name}"))
                    ref=[r for r in rows if r["mode"]==mode and r["seed"]=="200"
                         and r["method"]=="guarded"]
                    for (t,pos,state),r in zip(list(inspect(folder,[12,24]))[1:],ref,strict=True):
                        self.assertEqual(t,int(r["frame"]))
                        self.assertEqual(state,r["status"])
                        if pos is not None:
                            self.assertAlmostEqual(pos[0],float(r["x"]))
                            self.assertAlmostEqual(pos[1],float(r["y"]))
