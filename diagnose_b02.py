import csv
from collections import Counter
from pathlib import Path

def diagnose(path):
    with path.open(newline="") as f:
        groups={}
        for r in csv.DictReader(f):
            if r["group"]=="boundary" and r["method"].startswith("three_"):
                groups.setdefault((r["seed"],r["method"]),[]).append(r)
    totals=Counter()
    for key,rows in groups.items():
        end=max((i for i,r in enumerate(rows) if r["label"] in ("hold","false")),default=-1)
        if end<0:
            continue
        win=rows[end+1:end+4]
        totals["windows"]+=1
        totals["recovered"]+=any(r["label"]=="ok" for r in win)
        totals["all_encoder_missing"]+=all(24<=int(r["frame"])<=28 for r in win)
        for r in win:
            totals["dropout" if 24<=int(r["frame"])<=28 else r["status"]+"_"+r["label"]]+=1
    return dict(totals)

if __name__=="__main__":
    print(diagnose(Path("v2/confirm/frames.csv")))
