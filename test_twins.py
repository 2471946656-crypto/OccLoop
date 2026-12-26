import csv
import io
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

from b04 import CASES,MODELS,SEEDS

BASE=Path(__file__).parent/"recovery/twins"


class TwinTest(unittest.TestCase):
    def test_twins(self):
        with ZipFile(BASE/"inputs.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(sum(n.endswith(".png") for n in z.namelist()),4320)
            for s in SEEDS:
                get=lambda c,n:z.read(f"{c}/{s}/{n}")
                for name in ["cover.json","encoder.csv"]+[f"{i:03}.png" for i in range(60)]:
                    self.assertEqual(get("return",name),get("identical",name))
                self.assertNotEqual(get("return","truth.csv"),get("identical","truth.csv"))
                self.assertEqual(get("tint","truth.csv"),get("identical","truth.csv"))
                self.assertNotEqual(get("tint","050.png"),get("return","050.png"))

    def test_outcomes(self):
        summary=json.loads((BASE/"summary.json").read_text())
        with ZipFile(BASE/"inputs.zip") as z,(BASE/"frames.csv").open(newline="") as f:
            gt={(c,str(s)):list(csv.DictReader(io.StringIO(z.read(f"{c}/{s}/truth.csv").decode())))
                for c in CASES for s in SEEDS}
            errors={(c,m):[] for c in CASES for m in MODELS}
            predictions={}
            for r in csv.DictReader(f):
                c,s,t,m=r["case"],r["seed"],int(r["frame"]),r["method"]
                row=gt[c,s][t]
                predictions[c,s,t,m]=(r["x"],r["y"],r["status"])
                if row["removed"]=="1" and r["x"]:
                    errors[c,m].append(s)
                    self.assertEqual(r["label"],"ghost")
            self.assertEqual(len(predictions),72*59*3)
            for (c,s,t,m),p in predictions.items():
                if c=="return":
                    self.assertEqual(p,predictions["identical",s,t,m])
            for (c,m),seq in errors.items():
                self.assertEqual(len(set(seq)),summary[c][m]["takeover_clips"])
                self.assertEqual(len(seq),summary[c][m]["ghost_frames"])
