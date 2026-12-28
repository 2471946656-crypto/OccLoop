"""Stream-separated fitting, checkpoint selection and calibration, all from earlier rounds."""
import numpy as np
import torch
from b44_evidence import (FITTING, TUNING, CALIBRATING, source, singles, CACHE, stream, load)
from b44_bank import ROOT

OUT = ROOT/'joint'
BLOCKS = range(36,116,20)
FIT = FITTING+[('b44',i+j) for i in BLOCKS for j in range(12)]
VAL = TUNING+[('b44',i+j) for i in BLOCKS for j in range(12,16)]
CAL = CALIBRATING+[('b44',i+j) for i in BLOCKS for j in range(16,20)]


def read(ids):
    record = load(ids)
    records = []
    for name,j in ids:
        with np.load(source(name,j)) as f:
            records.append(singles(f['restored']))
    record['c'] = np.concatenate(records)
    assert np.array_equal(record['valid'],np.isfinite(record['c']).all((1,2,3)))
    return record


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    for i,(name,j) in enumerate(FIT+VAL+CAL):
        f = CACHE/f'{name}_{j:03d}.npz'
        if not f.exists():
            np.savez(f,**stream(name,j))
        if (i+1)%16==0:
            print(i+1,flush=True)
    seeds = [np.unique(load(ids)['seed']) for ids in (FIT,VAL,CAL)]
    assert len(np.unique(np.concatenate(seeds))) == sum(map(len,seeds)) == 152*80
    np.savez_compressed(OUT/'splits.npz',fit=seeds[0],val=seeds[1],cal=seeds[2])


if __name__=='__main__':
    prepare()
