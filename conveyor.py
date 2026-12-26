"""Generate paired conveyor sequences and replay solely from exported observations."""
import csv
import json
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from belt import Belt,load
from tracker import Tracker,proposals

METHODS=("motion_one","rule","rule_dual","origin","recent","dual","guarded")
MODES=("nominal","drift","dropout","slip")


def generate(root,seed,mode):
    root.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    gap=int(rng.integers(18,26))
    v=rng.uniform(2.1,2.6)
    start=int(rng.integers(14,20))
    gain=rng.choice([-1,1])*rng.uniform(.07,.13)
    y=int(rng.integers(21,28))
    with (root/"encoder.csv").open("w",newline="") as a,(root/"truth.csv").open("w",newline="") as b:
        enc,gt=csv.writer(a),csv.writer(b)
        enc.writerow(["file","travel_px"])
        gt.writerow(["frame","x","y","visible_pixels"])
        for t in range(52):
            travel=v*(t-min(4,max(0,t-start)))
            slip=min(8,max(0,travel-49)) if mode=="slip" else 0
            x=round(12+travel-slip)
            observed=travel*(1+gain if mode=="drift" else 1)+rng.normal(0,.35)
            if mode=="dropout" and 28<=t<=33:
                observed=float("nan")
            im=np.full((48,152,3),[28,37,49],np.uint8)
            mask=np.zeros(im.shape[:2],bool)
            mask[y-4:y+5,x-4:x+5]=True
            for u in (x,round(12+travel)+gap,round(12+travel)-gap):
                if 0<=u<152:
                    im[y-4:y+5,max(0,u-4):u+5]=(222,72,45)
            im[:,52:78]=94
            mask[:,52:78]=False
            file=f"{t:03}.png"
            Image.fromarray(im).save(root/file)
            enc.writerow([file,observed])
            gt.writerow([t,x,y,int(mask.sum())])


def replay(root):
    with (root/"encoder.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    weights=load()
    predictions=[]
    for t,row in enumerate(rows):
        with Image.open(root/row["file"]) as im:
            blobs=proposals(np.asarray(im))
        d=float(row["travel_px"])
        if t==0:
            first=min(blobs,key=lambda q: abs(q.pos[0]-12))
            models={m:Tracker(weights,first,m) if m=="motion_one" else
                    Belt(first,d,weights,m) for m in METHODS}
            continue
        for m,model in models.items():
            if m=="motion_one":
                pos=model.step(blobs,t)
                status="update" if pos is not None else "reject"
            else:
                pos,status=model.step(blobs,d)
            predictions.append((t,m,status,pos))
    return predictions


def run(out,seeds):
    out.mkdir(parents=True,exist_ok=False)
    summary={}
    with (out/"predictions.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow("mode seed frame method status x y error_px outcome".split())
        for mode in MODES:
            stats={m:dict(correct=0,wrong=0,miss=0,false_update=0,hold=0) for m in METHODS}
            for seed in seeds:
                folder=out/mode/str(seed)
                generate(folder,seed,mode)
                pred=replay(folder)
                with (folder/"truth.csv").open(newline="") as g:
                    gt=list(csv.DictReader(g))
                for t,m,status,pos in pred:
                    r=gt[t]
                    visible=int(r["visible_pixels"])>0
                    e=None if pos is None else float(np.linalg.norm(pos-[int(r["x"]),int(r["y"])]))
                    if visible:
                        label="miss" if e is None else "correct" if e<=3 else "wrong"
                    else:
                        label="hold" if e is None else "false_update"
                    stats[m][label]+=1
                    writer.writerow([mode,seed,t,m,status,*(pos if pos is not None else ["",""]),e,label])
            summary[mode]=stats
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    (out/"config.json").write_text(json.dumps(dict(seeds=list(seeds),modes=MODES,frames=52,tolerance_px=3),indent=2))
    manifest={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out.rglob("*")) if p.is_file()}
    (out/"sha256.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--start",type=int,default=200)
    p.add_argument("--count",type=int,default=16)
    a=p.parse_args()
    run(a.out,range(a.start,a.start+a.count))
