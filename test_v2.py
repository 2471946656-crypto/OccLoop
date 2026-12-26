"""Regression checks for both V2 evaluation stages."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from cell import forward
from occv2 import Joint, load_model, observations, CONFIG
from b01 import predict,load,stats
from b02 import summarize,ROOT


class TestV2(unittest.TestCase):
    def test_recurrence(self):
        w=load_model(ROOT/"weights/v2.npz")
        self.assertEqual(sum(p.size for p in w),720)
        x=np.random.default_rng(917).normal(size=(64,4,11)).astype("f")
        neutral=[p.copy() for p in w]
        for p in neutral[1:3]:
            p.fill(0)
        np.testing.assert_allclose(forward(w,x,1)[0],forward(neutral,x,1)[0])
        self.assertGreater(np.max(abs(forward(w,x,3)[0]-forward(neutral,x,3)[0])),.01)
        np.testing.assert_allclose(forward(w,x,3)[0],forward(w,x[:,::-1],3)[0][:,::-1],atol=2e-6)

    def test_replay_without_truth(self):
        weights={k:load_model(ROOT/"weights"/(k+".npz")) for k in CONFIG}
        with ZipFile(ROOT/"inputs.zip") as z,tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for name in ["encoder.csv","cover.json"]+[f"{t:03}.png" for t in range(56)]:
                (folder/name).write_bytes(z.read("boundary/15002/"+name))
            results=predict(folder,load(),weights)
            self.assertFalse((folder/"truth.csv").exists())
            with (ROOT/"frames.csv").open(newline="") as f:
                expected=[r for r in csv.DictReader(f) if r["group"]=="boundary" and r["seed"]=="15002"]
            for (t,m,pos,state),r in zip(results,expected,strict=True):
                self.assertEqual((t,m,state),(int(r["frame"]),r["method"],r["status"]))
                if pos is not None:
                    np.testing.assert_allclose(pos,[float(r["x"]),float(r["y"])])
                if 24<=t<29:
                    self.assertIsNone(pos)

    def test_recompute(self):
        for folder,func,n in ((ROOT,stats,3584),(ROOT/"confirm",summarize,5376)):
            with ZipFile(folder/"inputs.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(sum(x.endswith(".png") for x in z.namelist()),n)
            self.assertEqual(func(folder/"frames.csv"),json.loads((folder/"summary.json").read_text()))
    def test_all_labels_against_raw_truth(self):
        import io
        for folder,nmethods in ((ROOT,8),(ROOT/"confirm",10)):
            with ZipFile(folder/"inputs.zip") as z,(folder/"frames.csv").open(newline="") as f:
                truth={}
                for name in z.namelist():
                    if name.endswith("/truth.csv"):
                        group,seed,_=name.split("/")
                        for row in csv.DictReader(io.StringIO(z.read(name).decode())):
                            if int(row["frame"]):
                                truth[group,seed,row["frame"]]=row
                seen=set()
                for row in csv.DictReader(f):
                    key=row["group"],row["seed"],row["frame"]
                    self.assertNotIn((key,row["method"]),seen)
                    seen.add((key,row["method"]))
                    ref=truth[key]
                    if not int(ref["visible_pixels"]):
                        expected="false" if row["x"] else "hold"
                    elif not row["x"]:
                        expected="miss"
                    else:
                        d2=sum((float(row[k])-float(ref[k]))**2 for k in "xy")
                        expected="ok" if d2<=9 else "wrong"
                    self.assertEqual(expected,row["label"])
                self.assertEqual(len(seen),len(truth)*nmethods)
