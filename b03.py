"""B03 paired return/reverse/removed benchmark; see recovery/plan.md."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from recover import replay,METHODS
from bundle import pack

SEEDS=range(17000,17048)
GROUPS=("forward","reverse","removed")


def generate(folder,seed,group):
    folder.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    h=int(rng.integers(3,6))
    w=h+int(rng.integers(1,4))
    gap=int(rng.integers(30,40))
    speed=rng.uniform(2,2.6)
    bias=rng.uniform(.85,1.15)
    slip=rng.uniform(3,11)
    left=int(rng.integers(46,61))
    right=left+int(rng.integers(24,36))
    shift=int(rng.choice([-3,-2,2,3]))
    start=int(rng.integers(19,31))
    length=int(rng.integers(4,9))
    (folder/"cover.json").write_text(json.dumps([left+shift,right+shift]))
    travel=0.
    gone=False
    with (folder/"encoder.csv").open("w",newline="") as f,(folder/"truth.csv").open("w",newline="") as g:
        enc,gt=csv.writer(f),csv.writer(g)
        enc.writerow(["file","travel_px"])
        gt.writerow(["frame","x","y","visible_pixels","removed"])
        for t in range(60):
            if t and t not in (11,12,13,41):
                travel+=speed*(1+.3*np.cos(t/4))
            d=travel*bias+rng.normal(0,.52)
            if start<=t<start+length:
                d=float("nan")
            x=round(14+travel+(-1 if group=="reverse" else 1)*np.clip(travel-left+11,0,slip))
            y=22+round(1.5*np.cos(t/5))
            count=sum(not left<=u<right for u in range(x-w,x+w+1))*(2*h+1)
            if not count and group=="removed":
                gone=True
            im=Image.new("RGB",(232,46),(28,32,43))
            draw=ImageDraw.Draw(im)
            centers=[14+round(travel)-gap,14+round(travel)+gap]
            if not gone:
                centers.append(x)
            for u in centers:
                draw.rectangle((u-w,y-h,u+w,y+h),fill=(210,70,56))
            draw.rectangle((left,0,right-1,45),fill=(88,88,88))
            file=f"{t:03}.png"
            im.save(folder/file)
            enc.writerow([file,d])
            gt.writerow([t,"" if gone else x,"" if gone else y,0 if gone else count,int(gone)])
    if group=="removed" and not gone:
        raise ValueError("Missing removal event")


def analyze(path):
    cases={(g,s,m):[] for g in GROUPS for s in SEEDS for m in METHODS}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            cases[r["group"],int(r["seed"]),r["method"]].append(r["label"])
    report={}
    rates={}
    for group in GROUPS:
        report[group]={}
        for method in METHODS:
            counts=Counter()
            recovered=[]
            stable=0
            delays=[]
            for seed in SEEDS:
                seq=cases[group,seed,method]
                assert len(seq)==59
                counts.update(seq)
                if group=="removed":
                    continue
                hidden=[i for i,v in enumerate(seq) if v in ("false","hold")]
                post=seq[max(hidden)+1:] if hidden else []
                if len(post)<3:
                    recovered.append(np.nan)
                    continue
                recovered.append(int("ok" in post[:3]))
                stable+=int(post[:3]==["ok"]*3)
                if "ok" in post:
                    delays.append(post.index("ok"))
            row={k:counts[k] for k in ("ok","wrong","miss","false","hold","ghost","absent")}
            if recovered:
                rates[group,method]=np.array(recovered)
                row.update(recovered=int(np.nansum(recovered)),eligible=int(np.isfinite(recovered).sum()),
                           three_correct=stable,ever=len(delays),median_delay=float(np.median(delays)) if delays else None)
            report[group][method]=row
    idx=np.random.default_rng(3003).integers(len(SEEDS),size=(20000,len(SEEDS)))
    report["comparisons"]={}
    for base in ("v2","rule","both"):
        diff=np.nanmean([rates[g,"recover"]-rates[g,base] for g in GROUPS[:2]],axis=0)*100
        report["comparisons"][base]=dict(delta_pp=float(np.nanmean(diff)),
              ci975=np.nanpercentile(np.nanmean(diff[idx],axis=1),[1.25,98.75]).tolist())
    return report


def run(out,source=None):
    out.mkdir(parents=True,exist_ok=False)
    with (out/"frames.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow("group seed frame method x y status error label".split())
        for group in GROUPS:
            for seed in SEEDS:
                folder=(source or out/"inputs")/group/str(seed)
                if source is None:
                    generate(folder,seed,group)
                output=list(replay(folder))
                with (folder/"truth.csv").open(newline="") as h:
                    gt=list(csv.DictReader(h))
                for t,m,pos,status in output:
                    row=gt[t]
                    err=None
                    if int(row["removed"]):
                        label="absent" if pos is None else "ghost"
                    elif not int(row["visible_pixels"]):
                        label="hold" if pos is None else "false"
                    else:
                        if pos is not None:
                            err=float(np.linalg.norm(pos-[int(row["x"]),int(row["y"])]))
                        label="miss" if pos is None else "ok" if err<=3 else "wrong"
                    writer.writerow([group,seed,t,m,*(pos if pos is not None else ["",""]),status,err,label])
    if source is None:
        pack(out/"inputs",out/"inputs.zip")
    report=analyze(out/"frames.csv")
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report["comparisons"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--source",type=Path)
    a=parser.parse_args()
    run(a.out,a.source)
