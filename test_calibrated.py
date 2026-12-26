import csv
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from calibrated import complete,stream
from tracker import Blob


class TestCalibration(unittest.TestCase):
    def test_geometry(self):
        color=np.zeros(3)
        first=Blob(np.array([12,20]),color,81)
        parts=[Blob(np.array([x,20]),color,27) for x in (50,79,90)]
        fixed=complete(parts,first,[52,78])
        self.assertEqual([b.pos[0] for b in fixed],[53,76,90])
        self.assertEqual([b.area for b in parts],[27,27,27])

    def test_archive(self):
        data=Path(__file__).parent/"data"
        with (data/"calibration/stress/frames.csv").open(newline="") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),32*59*5)
        with ZipFile(data/"stress.zip") as z:
            cfg=json.loads(z.read("config.json"))
            for mode in cfg["modes"]:
                with tempfile.TemporaryDirectory() as tmp:
                    base=Path(tmp)
                    for name in ["encoder.csv"]+[f"{i:03}.png" for i in range(60)]:
                        (base/name).write_bytes(z.read(f"{mode}/330/{name}"))
                    found=list(stream(base,[12,24],cfg["covers"]["330"]))[1:]
                    expected=[r for r in rows if r["method"]=="calibrated" and
                              r["mode"]==mode and r["seed"]=="330"]
                    for (t,pos,state),r in zip(found,expected,strict=True):
                        self.assertEqual((str(t),state),(r["frame"],r["status"]))
                        if pos is not None:
                            np.testing.assert_allclose(pos,[float(r["x"]),float(r["y"])])
                        if mode=="mixed" and 25<=t<=28:
                            self.assertEqual(state,"encoder_missing")
