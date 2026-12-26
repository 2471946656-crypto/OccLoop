"""Paired evaluation on archived observations. Truth is opened only after inference."""
import csv
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from calibrated import Calibrated
from belt import load
from tracker import proposals


def replay(folder,cover,weights):
    rows=[]
    with (folder/"encoder.csv").open(newline="") as f:
        for t,r in enumerate(csv.DictReader(f)):
            with Image.open(folder/r["file"]) as im:
                blobs=proposals(np.asarray(im.convert("RGB")))
            d=float(r["travel_px"])
            if t==0:
                first=min(blobs,key=lambda b:abs(b.pos[0]-12))
                models={name:Calibrated(first,d,weights,c,a,rule)
                        for name,c,a,rule in [
                            ("guarded",None,False,False),("shape",cover,False,False),
                            ("gain",None,True,False),("rule_plus",cover,True,True),
                            ("calibrated",cover,True,False)]}
                continue
            for name,model in models.items():
                pos,state=model.step(blobs,d)
                rows.append((t,name,state,pos))
    return rows


def run(root,out):
    out.mkdir(parents=True,exist_ok=False)
    weights=load()
    config=json.loads((root/"config.json").read_text())
    stats={}
    with (out/"frames.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("mode seed frame method status x y error_px outcome".split())
        for mode in config["modes"]:
            stats[mode]={}
            for seed in config["seeds"]:
                folder=root/mode/str(seed)
                cover=config.get("covers",{}).get(str(seed),[52,78])
                pred=replay(folder,cover,weights)
                with (folder/"truth.csv").open(newline="") as g:
                    truth=list(csv.DictReader(g))
                for t,name,state,pos in pred:
                    r=truth[t]
                    err=None if pos is None else float(np.linalg.norm(pos-[int(r["x"]),int(r["y"])]))
                    if int(r["visible_pixels"])>0:
                        outcome="miss" if err is None else "correct" if err<=3 else "wrong"
                    else:
                        outcome="hold" if err is None else "false_update"
                    w.writerow([mode,seed,t,name,state,*(pos if pos is not None else ["",""]),err,outcome])
                    stats[mode].setdefault(name,Counter())[outcome]+=1
    (out/"summary.json").write_text(json.dumps(stats,indent=2))
    for name in stats[mode]:
        print(name,dict(sum((v[name] for v in stats.values()),Counter())))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
