"""Track an object selected by one pixel coordinate in the first RGB frame."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from tracker import Tracker, proposals


def infer(folder, weights, point, method):
    with np.load(weights, allow_pickle=False) as archive:
        params = [archive[f"arr_{i}"] for i in range(5)]
    files = sorted(folder.glob("*.png"))
    if not files:
        raise ValueError("Expected zero-padded PNG filenames")
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["file","state","x","y"])
    for i,file in enumerate(files):
        with Image.open(file) as frame:
            blobs = proposals(np.asarray(frame.convert("RGB")))
        if i == 0:
            if not blobs:
                raise ValueError("No saturated component in the initial frame")
            first = min(blobs,key=lambda b: np.linalg.norm(b.pos-point))
            model = Tracker(params, first, method)
            pos = first.pos
        else:
            pos = model.step(blobs,i)
        writer.writerow([file.name,"hold","",""] if pos is None else
                        [file.name,"update",*pos])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("x",type=float)
    p.add_argument("y",type=float)
    p.add_argument("--weights",type=Path,default=Path(__file__).parent/"results/weights.npz")
    p.add_argument("--method",default="motion_one",choices=["motion_one","motion","full","motion_nn"])
    a = p.parse_args()
    infer(a.folder,a.weights,np.array([a.x,a.y]),a.method)
