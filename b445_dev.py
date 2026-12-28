"""Past jobs for development of the causal weighting rule. First images only."""
from pathlib import Path
import json
import numpy as np
import torch
from b444_dev import GROUPS, sources,load as old
from b444_bank import NEW,ALL,file,scenario
from b444_physics import measured

OUT = Path('b44/history')
CACHE = Path('runs/b445')
DOMAINS = GROUPS+NEW


def schedule():
    prev = sources()
    for g in DOMAINS:
        for i,j in enumerate(k for k in ALL if scenario(k)==g):
            stage = ('fit','fit','fit','val','cal')[i%5]
            prev[stage].append(('fourth',j,file(j),g))
    return prev


def load(stage):
    with np.load(CACHE/(stage+'.npz')) as f:
        return {k:f[k] for k in f.files}


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    manifest,division = {},{}
    for stage,records in schedule().items():
        stored = old(stage)
        manifest[stage] = [(r,j,g) for r,j,_,g in records]
        rows = []
        for i,(round_,j,path,g) in enumerate(records):
            with np.load(path) as f:
                if round_=='fourth':
                    pred = measured(f['restored'][:,:12])
                    z,ok = pred['logit'],pred['ok']
                else:
                    use = slice(i*80,(i+1)*80)
                    np.testing.assert_array_equal(stored['seed'][use],f['seed'])
                    z,ok = stored['logit'][use],stored['ok'][use]
                rows.append(dict(logit=z,valid=ok,seed=f['seed'],y=f['truth'],group=DOMAINS.index(g)))
        data = {k:np.stack([a[k] for a in rows]) for k in rows[0]}
        np.savez(CACHE/(stage+'.npz'),**data)
        division[stage] = data['seed']
        print(stage,len(records),np.bincount(data['group']),flush=True)
    assert len(np.unique(np.concatenate(list(division.values()))))==560*80
    np.savez_compressed(OUT/'splits.npz',**division)
    (OUT/'development.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()
