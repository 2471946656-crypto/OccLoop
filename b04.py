"""B04 identity challenge. The hidden part is replaced without changing the path."""
import csv
import json
import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from recover import chroma, Recovery, measure, WEIGHTS, load_model, proposals
from b03 import generate, pack

SEEDS=range(18000,18024)
CASES=("return","identical","tint")
MODELS=("recover","rule","chroma")


def make(root,seed):
    base=root/"return"/str(seed)
    generate(base,seed,"forward")
    with (base/"truth.csv").open(newline="") as f:
        gt=list(csv.DictReader(f))
    start=next(i for i,r in enumerate(gt) if int(r["visible_pixels"])==0)
    rng=np.random.default_rng(seed+100)
    offset=int(rng.integers(16,29))
    for c in CASES[1:]:
        dest=root/c/str(seed)
        dest.mkdir(parents=True)
        for name in ("encoder.csv","cover.json"):
            shutil.copyfile(base/name,dest/name)
        with (dest/"truth.csv").open("w",newline="") as g:
            writer=csv.DictWriter(g,fieldnames=list(gt[0]))
            writer.writeheader()
            for i,r in enumerate(gt):
                writer.writerow(r if i<start else dict(r,x="",y="",visible_pixels=0,removed=1))
    with Image.open(base/"000.png") as im:
        mask=np.asarray(im)[:,:,0]==210
        h=(mask[:,14].sum()-1)//2
        w=(int(gt[0]["visible_pixels"])//(2*h+1)-1)//2
    for i,r in enumerate(gt):
        name=f"{i:03}.png"
        with Image.open(base/name) as im:
            rgb=np.asarray(im).astype(int)
        rgb+=round(14*np.sin(i/5))
        Image.fromarray(rgb.astype("uint8")).save(base/name)
        shutil.copyfile(base/name,root/"identical"/str(seed)/name)
        if i>=start:
            x,y=int(r["x"]),int(r["y"])
            patch=rgb[y-h:y+h+1,x-w:x+w+1]
            patch[:,:,2][patch[:,:,0]>160]+=offset
        Image.fromarray(rgb.astype("uint8")).save(root/"tint"/str(seed)/name)


def infer(folder,weights):
    cover=json.loads((folder/"cover.json").read_text())
    outputs=[]
    with (folder/"encoder.csv").open(newline="") as f:
        for t,r in enumerate(csv.DictReader(f)):
            with Image.open(folder/r["file"]) as im:
                rgb=np.asarray(im.convert("RGB"))
            blobs=proposals(rgb)
            d=float(r["travel_px"])
            if not t:
                k=int(np.argmin([abs(b.pos[0]-14) for b in blobs]))
                first=blobs[k]
                height=measure(rgb,blobs)[k]
                models={m:Recovery(first,height,d,cover,weights,"rule" if m=="rule" else "recover") for m in MODELS}
                continue
            for m,model in models.items():
                selected=chroma(blobs,first) if m=="chroma" else blobs
                pos,state=model.step(t,selected,measure(rgb,selected),d)
                outputs.append((t,m,None if pos is None else tuple(pos),state))
    return outputs


def run(out,source=None):
    out.mkdir(parents=True,exist_ok=False)
    root=source or out/"inputs"
    weights=load_model(WEIGHTS)
    res={c:{m:dict(takeover_clips=0,ghost_frames=0,recovered=0,wrong=0) for m in MODELS} for c in CASES}
    with (out/"frames.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("case seed frame method x y status label".split())
        for seed in SEEDS:
            if source is None:
                make(root,seed)
            for c in CASES:
                folder=root/c/str(seed)
                pred=infer(folder,weights)
                if c=="return":
                    original=pred
                if c=="identical":
                    assert original==pred
                with (folder/"truth.csv").open(newline="") as h:
                    gt=list(csv.DictReader(h))
                labels={m:[] for m in MODELS}
                for t,m,pos,state in pred:
                    r=gt[t]
                    if int(r["removed"]):
                        label="ghost" if pos else "absent"
                    elif not int(r["visible_pixels"]):
                        label="false" if pos else "hold"
                    elif not pos:
                        label="miss"
                    else:
                        label="ok" if np.linalg.norm(np.array(pos)-[int(r["x"]),int(r["y"])])<=3 else "wrong"
                    w.writerow([c,seed,t,m,*(pos or ["",""]),state,label])
                    labels[m].append(label)
                for m,seq in labels.items():
                    a=res[c][m]
                    a["takeover_clips"]+=int("ghost" in seq)
                    a["ghost_frames"]+=seq.count("ghost")
                    a["wrong"]+=seq.count("wrong")
                    if c=="return":
                        end=max(i for i,k in enumerate(seq) if k in ("hold","false"))+1
                        a["recovered"]+=int("ok" in seq[end:end+3])
    if source is None:
        pack(root,out/"inputs.zip")
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print(res)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path)
    a=p.parse_args()
    run(a.out,a.source)
