"""Frozen B01 paired comparison. See v2/plan.md."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from audit_run import Matched
from calibrated import Calibrated
from belt import load
from bundle import pack
from occv2 import Joint, observations, load_model, CONFIG

SEEDS=range(15000,15032)
GROUPS=("square","boundary")
METHODS=["calibrated","matched","geometry",*CONFIG]


def generate(folder,seed,group):
    folder.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    boundary=group=="boundary"
    h=int(rng.integers(3,7))
    w=h+2*boundary
    # Same spacing, longitudinal motion and encoder noise for the pair.
    gap=int(rng.integers(30,39))
    speed=rng.uniform(1.95,2.65)
    gain=rng.uniform(.83,1.17)
    slip=rng.uniform(2,11)
    left=int(rng.integers(45,59))
    right=left+int(rng.integers(18,34))
    shift=int(rng.choice([-2,2]))*boundary
    (folder/"cover.json").write_text(json.dumps([left+shift,right+shift]))
    travel=0.
    with (folder/"encoder.csv").open("w",newline="") as f,(folder/"truth.csv").open("w",newline="") as g:
        enc,gt=csv.writer(f),csv.writer(g)
        enc.writerow(["file","travel_px"])
        gt.writerow(["frame","x","y","visible_pixels"])
        for t in range(56):
            if t and t not in (13,14,15,38):
                travel+=speed*(1+.35*np.sin(t/3))
            d=travel*gain+rng.normal(0,.56)
            if boundary and 24<=t<29:
                d=float("nan")
            x=round(14+travel+(1 if boundary else -1)*np.clip(travel-left+10,0,slip))
            y=22+round(1.3*np.cos(t/4))
            pic=Image.new("RGB",(208,46),(21,31,39))
            draw=ImageDraw.Draw(pic)
            for u in (x,14+round(travel)-gap,14+round(travel)+gap):
                draw.rectangle((u-w,y-h,u+w,y+h),fill=(206,75,59))
            draw.rectangle((left,0,right-1,45),fill=(87,87,87))
            visible=sum(not left<=u<right for u in range(x-w,x+w+1))*(2*h+1)
            name=f"{t:03}.png"
            pic.save(folder/name)
            enc.writerow([name,d])
            gt.writerow([t,x,y,visible])


def predict(folder,old,weights,config=CONFIG):
    cover=json.loads((folder/"cover.json").read_text())
    rows=[]
    for t,blobs,d in observations(folder):
        if not t:
            first=min(blobs,key=lambda q:abs(q.pos[0]-14))
            models={m:Calibrated(first,d,old,cover) for m in ("calibrated","matched")}
            models["matched"].model=Matched(first,d,old,"guarded")
            models["geometry"]=Joint(first,d,cover)
            for name,w in weights.items():
                models[name]=Joint(first,d,cover,w,config[name][0])
            continue
        for m,model in models.items():
            pos,status=model.step(t,blobs,d) if isinstance(model,Joint) else model.step(blobs,d)
            rows.append((t,m,pos,status))
    return rows


def stats(path):
    with path.open(newline="") as f:
        data={(g,m):[[] for s in SEEDS] for g in GROUPS for m in METHODS}
        for r in csv.DictReader(f):
            data[r["group"],r["method"]][int(r["seed"])-SEEDS.start].append(r["label"])
    res={}
    idx=np.random.default_rng(126).integers(len(SEEDS),size=(10000,len(SEEDS)))
    for g in GROUPS:
        res[g]={}
        scores={}
        for m in METHODS:
            counts=Counter()
            pct=[]
            recovered=0
            for seq in data[g,m]:
                assert len(seq)==55
                counts.update(seq)
                hidden=[i for i,label in enumerate(seq) if label in ("hold","false")]
                end=max(hidden)+1
                recovered+=int("ok" in seq[end:end+3])
                pct.append(100*seq.count("ok")/(55-len(hidden)))
            scores[m]=np.array(pct)
            res[g][m]=dict(counts,mean_pct=float(np.mean(pct)),recovered=recovered)
        for m in METHODS:
            delta=scores["v2"]-scores[m]
            res[g][m].update(delta_pp=float(delta.mean()),ci=np.percentile(delta[idx].mean(1),[2.5,97.5]).tolist())
    return res


def run(out,weights_dir,source=None):
    out.mkdir(parents=True,exist_ok=False)
    old=load()
    weights={k:load_model(weights_dir/(k+".npz")) for k in CONFIG}
    with (out/"frames.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow("group seed frame method x y status error label".split())
        for group in GROUPS:
            for seed in SEEDS:
                folder=(source or out/"inputs")/group/str(seed)
                if source is None:
                    generate(folder,seed,group)
                pred=predict(folder,old,weights)
                with (folder/"truth.csv").open(newline="") as g:
                    gt=list(csv.DictReader(g))
                for t,m,pos,state in pred:
                    r=gt[t]
                    e=None if pos is None else float(np.linalg.norm(pos-[int(r["x"]),int(r["y"])]))
                    if int(r["visible_pixels"]):
                        label="miss" if e is None else "ok" if e<=3 else "wrong"
                    else:
                        label="hold" if e is None else "false"
                    writer.writerow([group,seed,t,m,*(pos if pos is not None else ["",""]),state,e,label])
    if source is None:
        pack(out/"inputs",out/"inputs.zip")
    res=stats(out/"frames.csv")
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    for g,s in res.items():
        for m,v in s.items():
            print(g,m,round(v["mean_pct"],2),v.get("wrong",0),v.get("false",0),v["recovered"],np.round(v["ci"],2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--weights",type=Path,default=Path("v2/weights"))
    a=p.parse_args()
    run(a.out,a.weights,a.source)
