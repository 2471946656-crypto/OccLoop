"""Exploratory search only in DEV. Rank by uniqueness then mean remaining candidates."""
from itertools import combinations
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from b32_reach import read,ROOT,filter_paths
from b32_bank import DEV


def assess(chunk):
    obs,x = read(DEV)
    rows = []
    for t in chunk:
        f = filter_paths(obs,x,np.tile(np.array(t,int),(len(x),1)))
        size = f[:,-1].sum(1)
        rows.append(dict(ticks=t,unique=float((size==1).mean()),remaining=float(size.mean())))
    return rows


def search():
    sets = [t for k in range(1,10) for t in combinations(range(9),k)]
    with ProcessPoolExecutor(4) as pool:
        results = sum(pool.map(assess,[sets[j::4] for j in range(4)]),[])
    ranked = sorted(results,key=lambda d:(len(d['ticks']),-d['unique'],d['remaining'],d['ticks']))
    (ROOT/'dev_grid.json').write_text(json.dumps(ranked,indent=2)+'\n')
    for k in range(1,10):
        print(next(u for u in ranked if len(u['ticks'])==k))


if __name__=='__main__':
    search()
