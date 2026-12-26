"""B05 paired scores. Decisions run on RGB first, then truth is joined."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from view_policy import decide,load_net,POLICIES
from bundle import pack

ROOT=Path(__file__).parent/"b05"
SEEDS=range(21000,21048)


def analyze(path):
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    idx=np.random.default_rng(505).integers(48,size=(20000,48))
    scores={}
    result={}
    for method in POLICIES:
        records=[r for r in rows if r["policy"]==method]
        valid=[r for r in records if r["case"]!="clone"]
        assert len(valid)==96
        scores[method]=np.array([np.mean([int(r["correct"]) for r in valid if int(r["seed"])==s]) for s in SEEDS])
        result[method]=dict(correct=sum(int(r["correct"]) for r in valid),
            joint=sum(int(r["joint"]) for r in valid),
            same_accepted=sum(r["case"]=="return" and r["decision"]=="same" for r in valid),
            false_accept=sum(r["case"]=="swap" and r["decision"]=="same" for r in valid),
            abstain=sum(r["decision"]=="abstain" for r in valid),
            top_reads=sum(int(r["reads"]) for r in valid),
            clone_false_accept=sum(r["case"]=="clone" and r["decision"]=="same" for r in records))
    for base in ("front","geometry"):
        diff=100*(scores["learned"]-scores[base])
        result[base].update(learned_delta_pp=float(diff.mean()),
            ci975=np.percentile(diff[idx].mean(1),[1.25,98.75]).tolist())
    return result


def run(root,out,weights):
    out.mkdir(parents=True,exist_ok=False)
    net=load_net(weights)
    with (out/"decisions.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("seed case policy decision reads paid_frames frame x y error_px correct joint".split())
        for seed in SEEDS:
            for case in ("return","swap"):
                folder=root/str(seed)/case
                outputs={p:decide(folder,p,net) for p in POLICIES}
                with (folder/"truth.csv").open(newline="") as truth:
                    gt={int(r["frame"]):r for r in csv.DictReader(truth) if r["view"]=="overview"}
                for p,(answer,reads,t,pos) in outputs.items():
                    err=None if pos is None else float(np.linalg.norm(pos-[float(gt[t]["u"]),float(gt[t]["v"])]))
                    for label in (("return","clone") if case=="return" else ("swap",)):
                        ok=answer==("same" if label=="return" else "different")
                        joint=ok and (label!="return" or (err is not None and err<=3))
                        w.writerow([seed,label,p,answer,len(reads)," ".join(map(str,reads)),t,
                                    *(pos if pos is not None else ["",""]),err,int(ok),int(joint)])
    report=analyze(out/"decisions.csv")
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--weights",type=Path,default=ROOT/"net.npz")
    p.add_argument("--pack",action="store_true")
    a=p.parse_args()
    run(a.root,a.out,a.weights)
    if a.pack:
        pack(a.root,a.out/"inputs.zip")
