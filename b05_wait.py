"""B05.1 paired, no extra top images while waiting for position."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from bundle import pack
from view_policy import decide,load_net

ROOT=Path(__file__).parent/"b05"


def analyze(path):
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    idx=np.random.default_rng(5051).integers(24,size=(20000,24))
    results={}
    for policy in ("geometry","learned"):
        scores=[]
        result={}
        for version in ("instant","wait"):
            subset=[r for r in rows if r["policy"]==policy and r["version"]==version]
            assert len(subset)==48
            scores.append(np.array([np.mean([int(r["joint"]) for r in subset if int(r["seed"])==s]) for s in range(22000,22024)]))
            delays=[int(r["delay"]) for r in subset]
            result[version]=dict(joint=sum(int(r["joint"]) for r in subset),
                unresolved=sum(r["decision"]=="abstain" or (r["decision"]=="same" and not r["x"]) for r in subset),
                false_accept=sum(r["case"]=="swap" and r["decision"]=="same" for r in subset),
                reads=sum(int(r["reads"]) for r in subset),delayed=sum(d>0 for d in delays),
                total_frames=sum(delays),max_delay=max(delays))
        delta=(scores[1]-scores[0])*100
        result.update(delta_pp=float(delta.mean()),ci95=np.percentile(delta[idx].mean(1),[2.5,97.5]).tolist())
        results[policy]=result
    return results


def run(root,out):
    net=load_net(ROOT/"net.npz")
    out.mkdir(parents=True,exist_ok=False)
    with (out/"decisions.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("seed case policy version decision reads paid_frame frame delay x y error_px joint".split())
        for s in range(22000,22024):
            for case in ("return","swap"):
                folder=root/str(s)/case
                for policy in ("geometry","learned"):
                    now=decide(folder,policy,net)
                    late=decide(folder,policy,net,wait=True)
                    assert now[:2]==late[:2] and len(now[1])==2
                    with (folder/"truth.csv").open(newline="") as h:
                        gt={int(r["frame"]):r for r in csv.DictReader(h) if r["view"]=="overview"}
                    for version,(decision,queries,t,pos) in zip(("instant","wait"),(now,late)):
                        e=None if pos is None else float(np.linalg.norm(pos-[float(gt[t]["u"]),float(gt[t]["v"])]))
                        ok=decision=="different" if case=="swap" else decision=="same" and e is not None and e<=3
                        w.writerow([s,case,policy,version,decision,len(queries),queries[-1],t,t-queries[-1],
                                    *(pos if pos is not None else ["",""]),e,int(ok)])
    res=analyze(out/"decisions.csv")
    (out/"summary.json").write_text(json.dumps(res,indent=2))
    pack(root,out/"inputs.zip")
    print(res)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.root,a.out)
