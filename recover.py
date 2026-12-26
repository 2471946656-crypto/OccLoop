"""B03: causal rectangular-part recovery, using frozen V2 weights."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from occv2 import Joint, load_model
from tracker import proposals, Blob

WEIGHTS = Path(__file__).parent/"v2/confirm/weights/three_42.npz"
METHODS = ("v2", "clock", "box", "both", "recover", "rule")


def chroma(blobs,first):
    def key(c):
        return c[[0,2]]-c[1]
    return [b for b in blobs if np.max(np.abs(key(b.color)-key(first.color)))<=12]


def measure(rgb, blobs):
    # Measure the vertical span through each centroid in the component mask.
    mask = np.ptp(rgb.astype(np.int16), axis=2)>70
    spans=[]
    for b in blobs:
        x,y=np.rint(b.pos).astype(int)
        lo=hi=y
        while lo>0 and mask[lo-1,x]:
            lo-=1
        while hi+1<len(mask) and mask[hi+1,x]:
            hi+=1
        spans.append(hi-lo+1)
    return spans


class Clock:
    def __init__(self,d):
        self.last=0
        self.d=d
        self.rates=[]

    def read(self,t,d):
        age=t-self.last
        if np.isfinite(d):
            self.rates=(self.rates+[(d-self.d)/age])[-5:]
            self.d,self.last=d,t
            return d
        if age<=8 and self.rates:
            return self.d+age*np.clip(np.median(self.rates),0,6)
        return np.nan


class Recovery:
    def __init__(self,first,height,d,cover,weights,method):
        self.mode=method
        self.core=Joint(first,d,cover,None if method=="rule" else weights)
        self.clock=Clock(d)
        self.height=height
        self.width=first.area/height
        self.last_x=first.pos[0]

    def restore(self,blobs,spans):
        left,right=self.core.cover
        out=[]
        for b,height in zip(blobs,spans,strict=True):
            w=b.area/height
            x=b.pos[0]
            if height==self.height and 1<=w<self.width and w.is_integer():
                # Infer center from the outer (unclipped) edge, not cover position.
                if abs(x+(w-1)/2-(left-1))<=3:
                    x+=(self.width-w)/2
                elif abs(x-(w-1)/2-right)<=3:
                    x-=(self.width-w)/2
            if x!=b.pos[0]:
                b=Blob(np.array([x,b.pos[1]]),b.color,self.core.first.area)
            out.append(b)
        return out

    def step(self,t,blobs,spans,raw):
        m=self.core
        d=self.clock.read(t,raw) if self.mode not in ("box","v2") else raw
        if self.mode not in ("clock","v2"):
            blobs=self.restore(blobs,spans)
        advanced=self.mode in ("rule","recover")
        if advanced and np.isfinite(d):
            left,right=m.cover
            # A reference band prevents capturing the next part after target removal.
            ratio=np.median(m.ratios) if m.ratios else 1.
            expected=m.first.pos[0]+ratio*(d-m.initial)
            blobs=[q for q in blobs if abs(q.pos[0]-expected)<=16 and
                   q.pos[0]>=self.last_x-2]
            if t-m.last>=2 and self.last_x<left+self.width and abs(expected-right)<=19:
                # Evidence must be visible at the exit. Never emit dead reckoning.
                exit_candidates=[q for q in blobs if
                    abs(q.pos[0]-right)<=self.width/2+4 and
                    abs(q.pos[1]-m.first.pos[1])<=4 and
                    np.linalg.norm(q.color-m.first.color)<45 and
                    q.area==m.first.area]
                if len(exit_candidates)==1:
                    pos=exit_candidates[0].pos
                    m.accept(t,d,pos)
                    self.last_x=pos[0]
                    return pos,"exit"
        pos,state=m.step(t,blobs,d)
        if pos is not None:
            self.last_x=pos[0]
        return pos,state


def replay(folder,methods=METHODS,point=(14,22)):
    weights=load_model(WEIGHTS)
    cover=json.loads((folder/"cover.json").read_text())
    with (folder/"encoder.csv").open(newline="") as f:
        for t,r in enumerate(csv.DictReader(f)):
            with Image.open(folder/r["file"]) as im:
                rgb=np.asarray(im.convert("RGB"))
            blobs=proposals(rgb)
            spans=measure(rgb,blobs)
            d=float(r["travel_px"])
            if t==0:
                if not blobs or not np.isfinite(d):
                    raise ValueError("Need valid initialization")
                k=int(np.argmin([np.linalg.norm(b.pos-point) for b in blobs]))
                first=blobs[k]
                models={m:Recovery(first,spans[k],d,cover,weights,"recover" if m=="chroma" else m) for m in methods}
                continue
            for m,model in models.items():
                if m=="chroma":
                    keep=chroma(blobs,first)
                    pos,status=model.step(t,keep,measure(rgb,keep),d)
                else:
                    pos,status=model.step(t,blobs,spans,d)
                yield t,m,pos,status


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--point",nargs=2,type=float,required=True)
    p.add_argument("--method",choices=METHODS+("chroma",),default="recover")
    a=p.parse_args()
    print("frame,x,y,status")
    for t,_,pos,status in replay(a.folder,[a.method],a.point):
        print(t,*(pos if pos is not None else ["",""]),status,sep=",")
