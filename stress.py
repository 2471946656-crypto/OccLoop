"""Stress split. The tracker receives the fixed cover calibration but no target mask."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from compare import run
from bundle import pack


def generate(out,seed,mode):
    out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    size=int(rng.choice([7,9,11]))
    h=size//2
    gap=int(rng.integers(size+11,size+19))
    left=int(rng.integers(43,59))
    right=left+int(rng.integers(15,34))
    rate=rng.uniform(1.95,2.4)
    slope=rng.choice([-1,1])*rng.uniform(.08,.16)
    y=int(rng.integers(17,30))
    with (out/"encoder.csv").open("w",newline="") as a,(out/"truth.csv").open("w",newline="") as b:
        enc,gt=csv.writer(a),csv.writer(b)
        enc.writerow(["file","travel_px"])
        gt.writerow(["frame","x","y","visible_pixels"])
        for t in range(60):
            travel=rate*(t-min(3,max(0,t-16))) + 3*np.sin(.22*t)
            slip=np.clip(travel-left+6,0,9) if mode=="mixed" else 0
            x=round(12+travel-slip)
            d=travel*(1+slope)+rng.normal(0,.65)
            if mode=="mixed" and 25<=t<=28:
                d=float("nan")
            img=rng.integers(21,46,(52,184,3),dtype=np.uint8)
            visible=np.zeros(img.shape[:2],bool)
            visible[y-h:y+h+1,x-h:x+h+1]=True
            for u in (x,round(12+travel)-gap,round(12+travel)+gap):
                if 0<=u<184:
                    img[y-h:y+h+1,max(0,u-h):u+h+1]=(225,68,51)
            img[:,left:right]=92
            visible[:,left:right]=False
            file=f"{t:03}.png"
            Image.fromarray(img).save(out/file)
            enc.writerow([file,d])
            gt.writerow([t,x,y,int(visible.sum())])
    return [left,right]


def main(dest):
    dest.mkdir(parents=True,exist_ok=False)
    cfg=dict(seeds=list(range(330,346)),modes=["vary","mixed"],covers={},frames=60,tolerance_px=3)
    for mode in cfg["modes"]:
        for seed in cfg["seeds"]:
            cfg["covers"][str(seed)]=generate(dest/"input"/mode/str(seed),seed,mode)
    (dest/"input/config.json").write_text(json.dumps(cfg,indent=2))
    run(dest/"input",dest/"scores")
    pack(dest/"input",dest/"stress.zip")


if __name__=="__main__":
    main(Path(sys.argv[1]))
