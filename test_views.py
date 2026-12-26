import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from b05_eval import ROOT,analyze
from view_policy import decide,load_net,POLICIES,rgb


class TestViews(unittest.TestCase):
    def test_pairs(self):
        for name,start,n in [("development",20000,32),("inputs",21000,48)]:
            with ZipFile(ROOT/(name+".zip")) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(sum(k.endswith(".png") for k in z.namelist()),n*88)
                for seed in range(start,start+n):
                    def get(case,key):
                        return z.read(f"{seed}/{case}/{key}")
                    self.assertEqual(get("return","frames.csv"),get("swap","frames.csv"))
                    self.assertEqual(get("return","top/000.png"),get("swap","top/000.png"))
                    diff=0
                    for t in range(22):
                        self.assertEqual(get("return",f"overview/{t:03}.png"),get("swap",f"overview/{t:03}.png"))
                        diff+=get("return",f"top/{t:03}.png")!=get("swap",f"top/{t:03}.png")
                    self.assertGreater(diff,0)
                    for case in ("return","swap"):
                        truth=list(csv.DictReader(io.StringIO(get(case,"truth.csv").decode())))
                        self.assertEqual(len(truth),44)
                        for a,b in zip(truth[::2],truth[1::2]):
                            self.assertEqual((a["frame"],a["time_s"],a["x"]),(b["frame"],b["time_s"],b["x"]))

    def test_budget(self):
        net=load_net(ROOT/"net.npz")
        self.assertEqual(sum(p.size for p in net),97)
        with (ROOT/"decisions.csv").open(newline="") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),48*3*6)
        for r in rows:
            n=int(r["reads"])
            self.assertEqual(n,dict(dense=6,front=0).get(r["policy"],2))
            times=list(map(int,r["paid_frames"].split()))
            self.assertEqual(len(times),n)
            if n==2:
                self.assertEqual(times,[0,int(r["frame"])])
        with ZipFile(ROOT/"inputs.zip") as z,tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"overview").mkdir()
            (folder/"top").mkdir()
            for s in ["frames.csv"]+[f"overview/{i:03}.png" for i in range(22)]:
                (folder/s).write_bytes(z.read("21000/swap/"+s))
            for p in POLICIES:
                r=next(r for r in rows if r["policy"]==p and r["seed"]=="21000" and r["case"]=="swap")
                allowed=list(map(int,r["paid_frames"].split()))
                actual=[]
                def reader(path):
                    t=int(path.stem)
                    self.assertIn(t,allowed)
                    actual.append(t)
                    return rgb(io.BytesIO(z.read("21000/swap/top/"+path.name)))
                answer,_,_,_=decide(folder,p,net,reader)
                self.assertEqual(actual,allowed)
                self.assertEqual(answer,r["decision"])
        self.assertEqual(analyze(ROOT/"decisions.csv"),json.loads((ROOT/"summary.json").read_text()))

    def test_wait_budget(self):
        from b05_wait import analyze as recompute
        base=ROOT/"wait"
        self.assertEqual(recompute(base/"decisions.csv"),json.loads((base/"summary.json").read_text()))
        with (base/"decisions.csv").open(newline="") as f:
            rows=list(csv.DictReader(f))
        with ZipFile(base/"inputs.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(sum(k.endswith(".png") for k in z.namelist()),2112)
            for early,late in zip(rows[::2],rows[1::2],strict=True):
                for key in ("seed","case","policy","decision","paid_frame","reads"):
                    self.assertEqual(early[key],late[key])
                self.assertEqual(late["reads"],"2")
                self.assertTrue(0<=int(late["delay"])<=4)
                if late["delay"]!="0":
                    self.assertFalse(early["x"])
                    self.assertEqual(early["decision"],"same")
            r=next(row for row in rows if row["delay"]!="0")
            prefix=r["seed"]+"/"+r["case"]+"/"
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp)
                (d/"overview").mkdir()
                (d/"top").mkdir()
                for k in ["frames.csv"]+[f"overview/{i:03}.png" for i in range(int(r["frame"])+1)]+["top/000.png",f"top/{int(r['paid_frame']):03}.png"]:
                    (d/k).write_bytes(z.read(prefix+k))
                ans,q,t,pos=decide(d,r["policy"],load_net(ROOT/"net.npz"),wait=True)
                self.assertEqual(q,[0,int(r["paid_frame"])])
                self.assertEqual(ans,r["decision"])
                self.assertEqual(t,int(r["frame"]))
                np.testing.assert_allclose(pos,[float(r["x"]),float(r["y"])])
