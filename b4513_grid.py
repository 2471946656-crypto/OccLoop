"""Precommitted limits, independent splits and case coupling for B45.13."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from b4512_grid import TIMES, SELECT, CASES, V, ERROR, OBS

ROOT = Path('b45/turns')
D, A, OMEGA, SLEW = .140, .40, 1.70, 3.20
NOMINAL = ('R','B','U','X')
SPLITS = {'fit':dict(R=16,B=16),'select':dict(R=8,B=8),
          'test':{law:36 for law in (*NOMINAL,'S')}}
KEYS = [(split,law) for split,families in SPLITS.items() for law in families]
BLOCK = 20
PER_SHARD = 4
SHARD = BLOCK*PER_SHARD


def design():
    with np.load('b45/design.npz') as f:
        data = dict(hom=f['hom'],time=TIMES,select=SELECT,cases=CASES,
                    limits=[V,ERROR,D,A,OMEGA,SLEW])
    for index,(split,law) in enumerate(KEYS):
        prefix = split+'_'+law
        seed,keep = [],[]
        for b in range(SPLITS[split][law]):
            seed.append(91300000+100000*index+100*b+
                        np.random.default_rng([451301,index,b]).permutation(BLOCK))
            order = np.random.default_rng([451302,index,b]).permutation(BLOCK)
            keep.append(order < (18 if split=='test' else BLOCK))
        data[prefix+'_seed'] = np.concatenate(seed)
        data[prefix+'_keep'] = np.concatenate(keep)
    return data


def shards(split,law):
    return range(SPLITS[split][law]//PER_SHARD)


def bank(split,law,index):
    return ROOT/'bank'/f'{split}_{law}_{index:02d}.npz'


def npz(path,**items):
    tmp = path.with_suffix('.part.npz')
    np.savez_compressed(tmp,**items)
    tmp.replace(path)


def save(path,record):
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',
                    encoding='utf-8',newline='\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    npz(ROOT/'design.npz',**design())
