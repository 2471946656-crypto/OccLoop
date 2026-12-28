"""Regenerate the same previous inputs, plus label-free geometric comparisons."""
import json
from pathlib import Path
import torch
import numpy as np
from b442_bank import file,OUT as OLD
from b44_evidence import singles, RULES, costs, extra, scores, M, two, smooth
from b443_physics import OUT, LABELS, PHYSICAL, BASE, measured, select

CACHE = Path('runs/b443')
STAGES = ['fit','val','cal']
SPLITS = {key:[j for j in range(128) if j%4 in slots]
          for key,slots in zip(STAGES,[(0,1),(2,),(3,)])}


def channels(c):
    z = np.nan_to_num(c)
    a,b = z[:,10],z[:,11]
    z = z[:,:10]
    x = np.concatenate([costs(z,a,b),extra(z,a,b)],axis=3)
    table = scores(x,M)
    table['dp'] = two(z,a,b,3,5)
    table['fitted'] = two(smooth(z),a,b,3,5)
    return np.stack([table[k] for k in RULES],2)


def observed(c):
    old = np.concatenate([channels(c[i:i+128]) for i in range(0,len(c),128)])
    return measured(c,old)


def load(stage):
    with np.load(CACHE/(stage+'.npz')) as f:
        return {k:f[k] for k in f.files}


def leaderboard(r,keys=PHYSICAL):
    mask = r['valid']
    y = r['truth']
    labels = r['evidence'].argmin(1)
    result = []
    for k in keys:
        wrong = (labels[:,LABELS.index(k)]!=y)|~mask
        # Give each of eight generators equal weight despite their different stream counts.
        rates = [float(wrong[r['group']==g].mean()) for g in range(8)]
        result.append([float(np.mean(rates)),int(wrong.sum()),k,rates])
    return sorted(result)


def prepare():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    with np.load(OLD/'policy.npz') as f:
        data = {k:f[k] for k in [*RULES,'kinetic_hard','expanded','ok','truth','seed']}
    for key in STAGES:
        rows = []
        for j in SPLITS[key]:
            with np.load(file(j)) as f:
                c = singles(f['restored'])
                valid = np.isfinite(c).all((1,2,3))
                true = np.repeat(f['truth'],4)
                seed = np.repeat(f['seed'],4)
            score = observed(c)
            for name,channel in [(k,k) for k in RULES]+[('kinetic_hard','hard_template'),('expanded','mixed_template')]:
                labels = score[:,:,LABELS.index(channel)].argmin(1)
                np.testing.assert_array_equal(np.where(valid,labels,-1),data[name][j].ravel(),err_msg=name)
            np.testing.assert_array_equal(valid,data['ok'][j].ravel())
            group = j//24 if j<96 else (j-96)//8+4
            rows.append(dict(evidence=score,truth=true,valid=valid,seed=seed,group=np.full(len(c),group)))
            if len(rows)%16==0:
                print(key,len(rows),flush=True)
        merged = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        np.savez(CACHE/(key+'.npz'),**merged)
        order = leaderboard(merged)
        print(order[0],flush=True)
        (OUT/(key+'_geometry.json')).write_text(json.dumps(order,indent=2)+'\n')
    (OUT/'development.json').write_text(json.dumps(SPLITS,indent=2)+'\n')


if __name__=='__main__':
    prepare()
