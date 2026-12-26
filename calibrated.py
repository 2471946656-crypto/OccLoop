"""Causal belt tracker for an axis-aligned rectangular part and a fixed vertical cover."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from belt import Belt, load
from tracker import Blob, proposals


def complete(blobs, first, cover):
    """Restore a clipped rectangle only if its visible edge touches the cover."""
    side = round(np.sqrt(first.area))
    if side*side != first.area:
        return list(blobs)
    result = []
    left, right = cover
    for b in blobs:
        width, rem = divmod(b.area, side)
        if rem == 0 and 0 < width < side:
            shift = (side-width)/2
            if abs(b.pos[0]+(width-1)/2-(left-1)) < .01:
                b = Blob(b.pos+[shift,0],b.color,first.area)
            elif abs(b.pos[0]-(width-1)/2-right) < .01:
                b = Blob(b.pos-[shift,0],b.color,first.area)
        result.append(b)
    return result


class Calibrated:
    def __init__(self,first,d,weights,cover,adapt=True,rule=False):
        self.model = Belt(first,d,weights,"rule_dual" if rule else "guarded")
        self.cover = cover
        self.adapt = adapt
        self.initial = d
        self.ratios = []

    def step(self,blobs,d):
        m = self.model
        if self.cover is not None:
            blobs = complete(blobs,m.first,self.cover)
        if self.adapt and self.ratios:
            gain = np.median(self.ratios)
            # Correct the origin reference only. The recent reference still
            # measures local travel differences in raw encoder coordinates.
            if np.isfinite(d):
                m.origin = m.first.pos-[self.initial,0]+[(gain-1)*(d-self.initial),0]
        pos,status = m.step(blobs,d)
        if self.adapt and pos is not None and d-self.initial >= 14:
            gain = (pos[0]-m.first.pos[0])/(d-self.initial)
            if .8 <= gain <= 1.2:
                self.ratios = (self.ratios+[gain])[-15:]
        return pos,status


def stream(folder,point,cover):
    with (folder/"encoder.csv").open(newline="") as f:
        for t,r in enumerate(csv.DictReader(f)):
            with Image.open(folder/r["file"]) as im:
                blobs=proposals(np.asarray(im.convert("RGB")))
            d=float(r["travel_px"])
            if t==0:
                if not blobs or not np.isfinite(d):
                    raise ValueError("First observation must be valid")
                first=min(blobs,key=lambda q:np.linalg.norm(q.pos-point))
                model=Calibrated(first,d,load(),cover)
                yield t,first.pos,"init"
            else:
                pos,status=model.step(blobs,d)
                yield t,pos,status


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--point",type=float,nargs=2,required=True)
    p.add_argument("--cover",type=int,nargs=2,required=True,metavar=("LEFT","RIGHT_EXCLUSIVE"))
    a=p.parse_args()
    if not 0 <= a.cover[0] < a.cover[1]:
        p.error("Expected 0 <= LEFT < RIGHT_EXCLUSIVE")
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(["frame","x","y","status"])
    for t,pos,status in stream(a.folder,a.point,a.cover):
        w.writerow([t,*(pos if pos is not None else ["",""]),status])
