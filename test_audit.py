"""Independent count and single-pass functional checks for A01."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from belt import load
from cell import forward


class Audit(unittest.TestCase):
    def test_one_pass(self):
        w,u,c,b,o=load()
        rng=np.random.default_rng(111)
        self.assertEqual(u.size+c.size,512)
        for n in (2,3,5,9):
            x=rng.uniform(-2,2,(32,n,6)).astype("f")
            p=forward((w,u,c,b,o),x,1)[0]
            q=forward((w,np.zeros_like(u),np.zeros_like(c),b,o),x,1)[0]
            np.testing.assert_array_equal(p,q)
            scores=(np.tanh(x@w+b)@o)[...,0]
            np.testing.assert_array_equal(p.argmax(1),scores.argmax(1))

    def test_archive(self):
        base=Path(__file__).parent/"audit"
        report=json.loads((base/"summary.json").read_text())
        counts=Counter()
        seen=set()
        with ZipFile(base/"inputs.zip") as z,(base/"frames.csv").open(newline="") as f:
            self.assertIsNone(z.testzip())
            self.assertEqual(sum(p.endswith(".png") for p in z.namelist()),3072)
            for row in csv.DictReader(f):
                group,seed,m,t=(row[k] for k in ("group","seed","method","t"))
                key=(group,seed,m,t)
                self.assertNotIn(key,seen)
                seen.add(key)
                if t=="1":
                    path=f"{group}/{seed}/truth.csv"
                    truth=list(csv.DictReader(z.read(path).decode().splitlines()))
                gt=truth[int(t)]
                if int(gt["visible_pixels"])==0:
                    label="false" if row["x"] else "hold"
                elif not row["x"]:
                    label="miss"
                else:
                    squared=sum((float(row[k])-int(gt[k]))**2 for k in ("x","y"))
                    label="ok" if squared<=9 else "wrong"
                self.assertEqual(label,row["label"])
                counts[group,m,label]+=1
        self.assertEqual(len(seen),64*47*4)
        for (group,m,label),n in counts.items():
            self.assertEqual(n,report[group][m][label])
