"""Train without test videos, then score paired RGB replays from frame 1."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cell import train
from scenes import clip
from tracker import Tracker, proposals

METHODS = ("nearest","motion_nn","one","shared","gate","motion_one","motion","full")


def episode(weights, seed, decoy, preview=None):
    frames = list(clip(seed,decoy))
    first = min(proposals(frames[0][0]),key=lambda b: np.linalg.norm(b.pos-frames[0][1]))
    trackers = {m:Tracker(weights,first,m) for m in METHODS}
    records = []
    for t,(im,gt,hidden) in enumerate(frames[1:],1):
        blobs = proposals(im)
        for m,tracker in trackers.items():
            pred = tracker.step(blobs,t)
            err = None if pred is None else float(np.linalg.norm(gt-pred))
            records.append((seed,int(decoy),t,m,int(hidden),err))
            if preview is not None and m=="full":
                pic = Image.fromarray(im).resize((384,256),Image.Resampling.NEAREST)
                draw = ImageDraw.Draw(pic)
                if pred is not None:
                    x,y = (pred+.5)*4
                    draw.rectangle((x-18,y-18,x+18,y+18),outline="white",width=2)
                draw.text((10,9),f"OccLoop   {t:02d}   "+("HOLD" if pred is None else "UPDATE"),fill="white")
                preview.append(pic)
    return records,trackers["full"].blocks,trackers["full"].checks


def run(out,seeds):
    out.mkdir(parents=True,exist_ok=False)
    weights = train()
    np.savez(out/"weights.npz", *weights)
    results = {}
    images = []
    with (out/"frames.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow("seed decoy frame method hidden error_px".split())
        for decoy in (False,True):
            data = []
            blocked = checks = 0
            for seed in seeds:
                rows,b,c = episode(weights,seed,decoy,images if decoy and seed==seeds[0] else None)
                writer.writerows(rows)
                data.extend(rows)
                blocked += b
                checks += c
            group = {"blocked":blocked,"checks":checks}
            for m in METHODS:
                visible = [e for _,_,_,method,h,e in data if method==m and not h]
                hidden = [e for _,_,_,method,h,e in data if method==m and h]
                group[m] = dict(visible=len(visible),correct=sum(e is not None and e<=3 for e in visible),
                                wrong=sum(e is not None and e>3 for e in visible),
                                hidden=len(hidden),false_update=sum(e is not None for e in hidden))
            results["decoy" if decoy else "control"] = group
    results["seeds"] = list(seeds)
    results["parameters"] = sum(w.size for w in weights)
    (out/"metrics.json").write_text(json.dumps(results,indent=2))
    images[0].save(out/"preview.gif", save_all=True, append_images=images[1:], duration=100,loop=0)
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--start",type=int,default=100)
    parser.add_argument("--count",type=int,default=32)
    args = parser.parse_args()
    run(args.out,range(args.start,args.start+args.count))
