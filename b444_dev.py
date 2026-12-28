"""All 12 earlier test laws as development. Only first draws, no intervention images."""
import json
from pathlib import Path
import torch
import numpy as np
from b44_bank import ROOT,FAMILIES,TEST as FIRST,scenario as a
from b442_bank import NEW as SECOND, TEST as S1,RECHECK as S2,scenario as b,file as bfile
from b443_bank import NEW as THIRD,ALL,scenario as c,file as cfile
from b444_physics import OUT, measured, NAMES

GROUPS = FAMILIES+SECOND+THIRD
CACHE = Path('runs/b444')


def sources():
    records = ([('first',j,ROOT/f'run{j:03d}.npz',a(j)) for j in FIRST]
               +[('second',j,bfile(j),b(j)) for j in [*S1,*S2]]
               +[('third',j,cfile(j),c(j)) for j in ALL])
    result = {k:[] for k in ['fit','val','cal']}
    for family in GROUPS:
        for i,record in enumerate(r for r in records if r[3]==family):
            stage = ('fit','fit','fit','val','cal')[i%5]
            result[stage].append(record)
    return result


def load(key):
    with np.load(CACHE/(key+'.npz')) as f:
        return {k:f[k] for k in f.files}


def prepare():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    seeds,manifest = [],{}
    for stage,records in sources().items():
        rows = []
        manifest[stage] = [(s,j,g) for s,j,_,g in records]
        for i,(s,j,file,g) in enumerate(records):
            with np.load(file) as f:
                pred = measured(f['restored'][:,:12])
                pred.update(label=f['truth'],seed=f['seed'],group=np.full(80,GROUPS.index(g)))
                rows.append(pred)
                seeds.extend(f['seed'])
            if (i+1)%48==0:
                print(stage,i+1,flush=True)
        packed = {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}
        print(stage,len(records),len(packed['label']),flush=True)
        np.savez(CACHE/(stage+'.npz'),**packed)
    assert len(np.unique(seeds))==len(seeds)==368*80
    (OUT/'development.json').write_text(json.dumps(manifest,indent=2)+'\n')
    np.savez_compressed(OUT/'splits.npz',**{k:load(k)['seed'] for k in manifest})


if __name__=='__main__':
    prepare()
