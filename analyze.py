"""Paired episode bootstrap. Never resample individual video frames."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np


def analyze(path):
    rows = defaultdict(list)
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["decoy"]=="1":
                rows[r["method"],int(r["seed"])].append(r)
    seeds = sorted({s for _,s in rows})
    indices = np.random.default_rng(93).integers(len(seeds),size=(10000,len(seeds)))
    values = {}
    for method in sorted({m for m,_ in rows}):
        scores = []
        for seed in seeds:
            episode = rows[method,seed]
            visible = [r for r in episode if r["hidden"]=="0"]
            hidden = [r for r in episode if r["hidden"]=="1"]
            ok = lambda r: bool(r["error_px"]) and float(r["error_px"])<=3
            last = int(hidden[-1]["frame"])
            post = [r for r in visible if int(r["frame"])>last]
            scores.append([np.mean([ok(r) for r in visible]),
                           np.mean([bool(r["error_px"]) for r in hidden]),
                           float(any(ok(r) for r in post[:3]))])
        values[method] = np.array(scores)
    for ref in ("motion_nn","motion","one"):
        diff = 100*(values["motion_one"]-values[ref])
        low, high = np.percentile(diff[indices].mean(1),[2.5,97.5],axis=0)
        print("motion_one minus",ref)
        for k,avg,l,h in zip(("visible","hidden_update","recover_in_3"),diff.mean(0),low,high):
            print(f"  {k}: {avg:+.2f} pp [{l:+.2f}, {h:+.2f}]")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
