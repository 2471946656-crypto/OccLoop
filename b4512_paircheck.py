"""Standalone exact replay of two alternative identities on each ambiguous release.

Python + NumPy. Reads only the public data and can verify a single record.
"""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

ROOT = Path('b45/lenses')
TICKS = (0,3,4,5,8)
CASES = ['clean','angle1','angle2','angle3','stale1','stale2','stale3']


def within(x,y,r,ticks=4):
    """Compare Euclidean distance with r*ticks/4 using only integer products."""
    vals = [float(v).as_integer_ratio() for v in [*x,*y,r]]
    unit = max(d for n,d in vals)
    a,b,c,d,size = (n*(unit//s) for n,s in vals)
    return 16*((a-c)**2+(b-d)**2) <= (size*ticks)**2


def verify(obs,motion,column,exit_bit):
    if not (0<=column<24 and column%2==exit_bit):
        raise ValueError('Wrong assignment code')
    omit = 1+column//8
    kept = [i for i in range(5) if i!=omit]
    mapping = [0,(column>>2)&1,(column>>1)&1,column&1]
    for j in range(2):
        for i in range(4):
            if not within(motion[i,j],motion[i+1,j],.16,TICKS[i+1]-TICKS[i]):
                raise ValueError('Speed violated',i,j)
        for i,bit in zip(kept,mapping):
            if not within(obs[i,j^bit],motion[i,j],.020):
                raise ValueError('Measurement violated',i,j)
    return omit


def load_cases():
    expected = {}
    with np.load(ROOT/'design.npz') as design:
        for law in ('R','B'):
            with np.load(ROOT/f'{law}.npz') as f:
                mask,truth,ctrl,seed = f['masks'][:,:,0,3],f['truth'],f['controls'][:,:,3],f['seed']
            for j,keep in enumerate(design[law+'_keep']):
                with np.load(ROOT/'bank'/f'{law}{j:02d}.npz') as b:
                    raw = b['restored']
                for k in np.flatnonzero(keep):
                    a = j*20+k
                    for h in range(7):
                        if mask[a,h]!=3:
                            if mask[a,h] != 1+truth[a,h] or ctrl[a,h]!=truth[a,h]:
                                raise ValueError('Singleton or DP discrepancy',int(seed[a]),h)
                            continue
                        obs = raw[k,4:9].copy()
                        if 1<=h<=3:
                            obs[h] = raw[k,8+h]
                        if 4<=h<=6:
                            obs[h-3] = obs[h-4]
                        expected[int(seed[a]),h] = (law,obs,truth[a,h],ctrl[a,h])
    return expected


def audit():
    expected = load_cases()
    path = ROOT/'alternatives.npz'
    stats = {law:{p:dict(pairs=0,dp_errors=0,same_skip=0,all_reliable=0)
                  for p in ('primary','stale')} for law in ('R','B')}
    with np.load(path) as f:
        out = dict(f)
    if not np.array_equal(out['times']*4,TICKS):
        raise ValueError('Times differ')
    for i,key in enumerate(zip(out['seed'],out['case'])):
        law,obs,y,pred = expected.pop(key)
        if not np.array_equal(obs,out['observed'][i]) or out['truth'][i]!=y or out['dp'][i]!=pred:
            raise ValueError('Input mismatch',key)
        columns = [int(c) for c in out['assignment'][i]]
        skipped = [verify(obs,out['position'][i,d],columns[d],d) for d in (0,1)]
        row = stats[law]['primary' if key[1]<4 else 'stale']
        row['pairs'] += 1
        row['same_skip'] += int(skipped[0]==skipped[1])
        row['dp_errors'] += int(y!=pred)
        # Did the two stored witnesses happen to fit even the potentially bad set?
        def fits(d):
            m = out['position'][i,d,skipped[d]]
            z = obs[skipped[d]]
            return any(all(within(m[j],z[j^bit],.020) for j in (0,1)) for bit in (0,1))
        row['all_reliable'] += int(fits(0) and fits(1))
    if expected:
        raise ValueError('Some ambiguous records were omitted')
    return dict(sha256=sha256(path.read_bytes()).hexdigest(),verified_pairs=len(out['seed']),
                verified_motions=2*len(out['seed']),stats=stats)


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
