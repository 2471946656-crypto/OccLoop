"""A01 frozen comparison. Generate RGB first, infer from saved inputs, score afterwards."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from calibrated import Calibrated
from belt import Belt,load
from tracker import proposals
from bundle import pack

METHODS=("guarded","rule_plus","matched","calibrated")
GROUPS=("square","boundary")
SEEDS=range(9100,9132)


class Matched(Belt):
    def select(self,blobs,offset,encoder,rule=False):
        if rule:
            return super().select(blobs,offset,encoder,True)
        costs=[]
        for b in blobs:
            distance=np.linalg.norm(b.pos-offset-[encoder,0])/np.sqrt(self.first.area)
            color=np.linalg.norm(b.color-self.first.color)/180
            costs.append(min(5,distance)+5*min(1,color)+abs(np.log(b.area/self.first.area)))
        k=int(np.argmin(costs))
        return k if costs[k]<=1.5 else None


def generate(folder,seed,group):
    folder.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    h=int(rng.choice([3,4,5]))
    w=h+(group=="boundary")*2
    gap=int(rng.integers(25,33))
    speed=rng.uniform(2.3,2.9)
    gain=rng.uniform(.84,1.16)
    slip=rng.uniform(3,10)
    l=int(rng.integers(41,51))
    r=l+int(rng.integers(18,30))
    delta=int(rng.choice([-2,2])) if group=="boundary" else 0
    (folder/"cover.json").write_text(json.dumps([l+delta,r+delta]))
    travel=0.
    with (folder/"encoder.csv").open("w",newline="") as f,(folder/"truth.csv").open("w",newline="") as g:
        inputs,truth=csv.writer(f),csv.writer(g)
        inputs.writerow(["file","travel_px"])
        truth.writerow(["frame","x","y","visible_pixels"])
        for t in range(48):
            if t and t not in (10,11,12):
                travel+=speed*(1+.28*np.cos(t/4))
            d=travel*gain+rng.normal(0,.48)
            if group=="boundary" and 21<=t<25:
                d=float("nan")
            x=round(14+travel-np.clip(travel-l+9,0,slip))
            y=21+round(np.sin(t/5))
            im=Image.new("RGB",(192,44),(28,36,43))
            draw=ImageDraw.Draw(im)
            for j in range(0,192,12):
                draw.line((j,0,j,43),fill=(42,47,53))
            for u in (x,14+round(travel)-gap,14+round(travel)+gap):
                draw.rectangle((u-w,y-h,u+w,y+h),fill=(211,68,57))
            draw.rectangle((l,0,r-1,43),fill=(99,99,99))
            vis=sum(not l<=u<r for u in range(x-w,x+w+1))*(2*h+1)
            name=f"{t:03}.png"
            im.save(folder/name)
            inputs.writerow([name,d])
            truth.writerow([t,x,y,vis])


def predict(folder,weights):
    cover=json.loads((folder/"cover.json").read_text())
    output=[]
    with (folder/"encoder.csv").open(newline="") as f:
        for t,row in enumerate(csv.DictReader(f)):
            with Image.open(folder/row["file"]) as pic:
                blobs=proposals(np.asarray(pic))
            d=float(row["travel_px"])
            if not t:
                first=min(blobs,key=lambda q:abs(q.pos[0]-14))
                models={m:Calibrated(first,d,weights,None if m=="guarded" else cover,
                                     m!="guarded",m=="rule_plus") for m in METHODS}
                models["matched"].model=Matched(first,d,weights,"guarded")
                continue
            for m,model in models.items():
                pos,state=model.step(blobs,d)
                output.append((m,t,pos,state))
    return output


def analyze(file):
    with file.open(newline="") as f:
        counts={(g,m):[Counter() for _ in SEEDS] for g in GROUPS for m in METHODS}
        for row in csv.DictReader(f):
            counts[row["group"],row["method"]][int(row["seed"])-SEEDS.start][row["label"]]+=1
    idx=np.random.default_rng(126).integers(len(SEEDS),size=(10000,len(SEEDS)))
    result={}
    for g in GROUPS:
        vals={}
        result[g]={}
        for m in METHODS:
            cs=counts[g,m]
            assert all(sum(c.values())==47 for c in cs)
            vals[m]=np.array([100*c["ok"]/(c["ok"]+c["wrong"]+c["miss"]) for c in cs])
            result[g][m]=dict(sum(cs,Counter()),mean_pct=float(vals[m].mean()))
        for m in METHODS[:-1]:
            diff=vals["calibrated"]-vals[m]
            result[g][m]["gain_pp"]=float(diff.mean())
            result[g][m]["ci95"]=np.percentile(diff[idx].mean(1),[2.5,97.5]).tolist()
    return result


def run(out,source=None):
    out.mkdir(parents=True,exist_ok=False)
    weights=load()
    with (out/"frames.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("group seed method t x y state error label".split())
        for group in GROUPS:
            for seed in SEEDS:
                folder=(source or out/"inputs")/group/str(seed)
                if source is None:
                    generate(folder,seed,group)
                output=predict(folder,weights)
                with (folder/"truth.csv").open(newline="") as g:
                    gt=list(csv.DictReader(g))
                for m,t,pos,state in output:
                    r=gt[t]
                    e=None if pos is None else float(np.linalg.norm(pos-[int(r["x"]),int(r["y"])]))
                    if int(r["visible_pixels"]):
                        label="miss" if e is None else "ok" if e<=3 else "wrong"
                    else:
                        label="hold" if e is None else "false"
                    w.writerow([group,seed,m,t,*(pos if pos is not None else ["",""]),state,e,label])
    if source is None:
        pack(out/"inputs",out/"inputs.zip")
    res=analyze(out/"frames.csv")
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    print(res)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path)
    a=p.parse_args()
    run(a.out,a.source)
