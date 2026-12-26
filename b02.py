"""B02: fresh seeds, paired comparisons across three initializations."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from b01 import GROUPS, generate, predict, pack, load, load_model
from occv2 import fit,samples

SEEDS=range(16000,16048)
CONFIG={f"{name}_{s}":(depth,False,s) for name,depth in [("single",1),("three",3)]
        for s in (42,43,44)}
CONFIG["v2"]=(3,True,42)
METHODS=["calibrated","matched","geometry",*CONFIG]
ROOT=Path(__file__).resolve().parent/"v2"


def train(source,out):
    out.mkdir(parents=True,exist_ok=False)
    data=samples(source)
    if len(data)!=2880:
        raise ValueError("Expected A01 training set")
    for m,cfg in CONFIG.items():
        if m!="v2":
            np.savez(out/(m+".npz"),*fit(data,*cfg))
    for a,b in zip(load_model(out/"three_42.npz"),load_model(ROOT/"weights/no_remove.npz")):
        np.testing.assert_allclose(a,b,atol=1e-5)


def summarize(path):
    groups={(g,m):[[] for _ in SEEDS] for g in GROUPS for m in METHODS}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            groups[r["group"],r["method"]][int(r["seed"])-SEEDS.start].append(r["label"])
    idx=np.random.default_rng(2026).integers(len(SEEDS),size=(20000,len(SEEDS)))
    result={}
    for g in GROUPS:
        values={}
        report={}
        for m in METHODS:
            rows=[]
            for labels in groups[g,m]:
                assert len(labels)==55
                hidden=[i for i,k in enumerate(labels) if k in ("hold","false")]
                end=max(hidden)+1 if hidden else len(labels)
                rows.append([100*labels.count("ok")/(55-len(hidden)),labels.count("wrong"),
                             labels.count("false"),int("ok" in labels[end:end+3]),labels.count("miss"),int(bool(hidden) and end+3<=len(labels))])
            values[m]=np.array(rows)
        for key in ("single","three"):
            values[key]=np.mean([values[f"{key}_{s}"] for s in (42,43,44)],axis=0)
        for m,v in values.items():
            report[m]=dict(mean_pct=float(v[:,0].mean()),wrong=float(v[:,1].sum()),
                           false_update=float(v[:,2].sum()),recovered=float(v[:,3].sum()),
                           missed=float(v[:,4].sum()),recovery_eligible=int(v[:,5].sum()))
            if m in ("single","geometry"):
                delta=values["three"][:,0]-v[:,0]
                report[m].update(delta_pp=float(delta.mean()),
                                 ci975=np.percentile(delta[idx].mean(1),[1.25,98.75]).tolist())
        result[g]=report
    return result


def run(out,weights,source=None):
    out.mkdir(parents=True,exist_ok=False)
    old=load()
    nets={m:load_model((ROOT/"weights" if m=="v2" else weights)/(m+".npz")) for m in CONFIG}
    with (out/"frames.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow("group seed frame method x y status error label".split())
        for group in GROUPS:
            for seed in SEEDS:
                folder=(source or out/"inputs")/group/str(seed)
                if source is None:
                    generate(folder,seed,group)
                pred=predict(folder,old,nets,CONFIG)
                with (folder/"truth.csv").open(newline="") as h:
                    truth=list(csv.DictReader(h))
                for t,m,pos,state in pred:
                    row=truth[t]
                    err=None if pos is None else float(np.linalg.norm(pos-[int(row["x"]),int(row["y"])]))
                    if int(row["visible_pixels"]):
                        label="miss" if err is None else "ok" if err<=3 else "wrong"
                    else:
                        label="hold" if err is None else "false"
                    writer.writerow([group,seed,t,m,*(pos if pos is not None else ["",""]),state,err,label])
    if source is None:
        pack(out/"inputs",out/"inputs.zip")
    results=summarize(out/"frames.csv")
    (out/"summary.json").write_text(json.dumps(results,indent=2))
    for g,r in results.items():
        for m in ("geometry","single","three","calibrated","v2"):
            print(g,m,r[m])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--weights",type=Path,default=ROOT/"confirm/weights")
    a=p.parse_args()
    run(a.out,a.weights,a.source)
