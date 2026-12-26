"""Two displacement references, one shared association network."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from cell import forward
from tracker import proposals


class Belt:
    def __init__(self, first, encoder, weights, method="dual"):
        self.first = first
        self.origin = self.recent = first.pos - [encoder,0]
        self.weights = weights
        self.method = method

    def select(self, blobs, offset, encoder, rule=False):
        x = np.zeros((len(blobs)+1,6), dtype="f")
        x[-1,4] = 1
        x[:,3] = .2
        for i,b in enumerate(blobs):
            x[i,0] = min(5,np.linalg.norm(b.pos-offset-[encoder,0])/np.sqrt(self.first.area))
            x[i,1] = min(1,np.linalg.norm(b.color-self.first.color)/180)
            x[i,2] = abs(np.log(b.area/self.first.area))
        if rule or self.method.startswith("rule"):
            cost = x[:-1,0]+5*x[:-1,1]+x[:-1,2]
            k = int(cost.argmin())
            return k if cost[k] <= .9 else None
        p = forward(self.weights,x[None],1)[0][0]
        k = int(p.argmax())
        return k if k<len(blobs) else None

    def step(self, blobs, encoder):
        if not np.isfinite(encoder):
            return None,"encoder_missing"
        if not blobs:
            return None,"no_candidates"
        a = self.select(blobs,self.origin,encoder)
        if self.method in ("dual","rule_dual","recent","guarded"):
            b = self.select(blobs,self.recent,encoder)
            if self.method=="recent":
                a=b
            elif a != b:
                return None,"disagree"
        if self.method=="guarded" and a is not None:
            # The learned choice must be supported by at least one geometric reference.
            if a not in (self.select(blobs,self.origin,encoder,True),
                         self.select(blobs,self.recent,encoder,True)):
                return None,"unsupported"
        if a is None:
            return None,"reject"
        pos = blobs[a].pos
        self.recent = pos - [encoder,0]
        return pos,"update"


def load():
    with np.load(Path(__file__).parent/"results/weights.npz",allow_pickle=False) as z:
        return [z[f"arr_{i}"] for i in range(5)]


def inspect(folder,point,method="guarded"):
    with (folder/"encoder.csv").open(newline="") as f:
        for t,r in enumerate(csv.DictReader(f)):
            with Image.open(folder/r["file"]) as im:
                blobs=proposals(np.asarray(im.convert("RGB")))
            d=float(r["travel_px"])
            if not t:
                if not blobs or not np.isfinite(d):
                    raise ValueError("Need visible initial target and valid encoder")
                first=min(blobs,key=lambda q: np.linalg.norm(q.pos-point))
                model=Belt(first,d,load(),method)
                yield t,first.pos,"init"
            else:
                pos,status=model.step(blobs,d)
                yield t,pos,status


if __name__=="__main__":
    import argparse
    import sys
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("x",type=float)
    p.add_argument("y",type=float)
    p.add_argument("--method",default="guarded",choices=["guarded","rule_dual","rule","dual","origin","recent"])
    a=p.parse_args()
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(["frame","x","y","status"])
    for t,pos,status in inspect(a.folder,[a.x,a.y],a.method):
        w.writerow([t,*(pos if pos is not None else ["",""]),status])
