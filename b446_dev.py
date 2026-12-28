"""Use prior releases only. No B44-DP test data or repeat renders are used in development."""
from pathlib import Path
import json
import numpy as np
import torch

from b41_dp import two
from b43_fit import smooth
from b444_train import temperature
from b445_filter import PARAMS
from b445_dev import schedule as previous, load as old, DOMAINS
from b445_bank import ALL, NEW, file, scenario
from b445 import CACHE as PRIOR
from b446_features import moments

OUT = Path('b44/axis')
CACHE = Path('runs/b446')
GROUPS = DOMAINS+NEW
BETA = 3.
STAGES = ('fit','val','cal')


def axis_dp(c,beta=BETA):
    q = np.nan_to_num(c)
    scale = np.array([1.,np.sqrt(beta)])
    return -two(smooth(q[:,:10])*scale,q[:,10]*scale,q[:,11]*scale,3,5)


def schedule():
    rows = previous()
    for code in GROUPS:
        for i,j in enumerate(a for a in ALL if scenario(a)==code):
            key = ('fit','fit','fit','val','cal')[i%5]
            rows[key].append(('fifth',j,file(j),code))
    return rows


def load(stage):
    with np.load(CACHE/(stage+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    with np.load(PRIOR/'observations.npz') as f:
        newer = {k:f[k][:,:,0].copy() for k in ('logit','ok','anisodp')}
        newer['seed'] = f['seed']
    split,manifest = {},{}
    for stage,records in schedule().items():
        old_data = old(stage)
        data = []
        manifest[stage] = [(r,j,g) for r,j,_,g in records]
        for i,(round_,j,src,g) in enumerate(records):
            with np.load(src) as f:
                seed,y,c = f['seed'],f['truth'],f['restored'][:,:12]
            valid = np.isfinite(c).all((1,2,3))
            extra = axis_dp(c)
            if round_=='fifth':
                z = newer['logit'][j]
                np.testing.assert_array_equal(seed,newer['seed'][j])
                np.testing.assert_array_equal(valid,newer['ok'][j])
                np.testing.assert_array_equal(np.where(valid,extra.argmax(1),-1),newer['anisodp'][j])
            else:
                np.testing.assert_array_equal(seed,old_data['seed'][i])
                np.testing.assert_array_equal(valid,old_data['valid'][i])
                z = old_data['logit'][i]
            data.append(dict(z=np.concatenate([z,extra[:,:,None]],2),mom=moments(c),
                             valid=valid,y=y,seed=seed,group=GROUPS.index(g)))
        d = {k:np.stack([item[k] for item in data]) for k in data[0]}
        split[stage] = d['seed']
        if stage=='fit':
            # First three rounds only. Match the data used for the original 16 scales.
            ids = np.array([r not in ('fourth','fifth') for r,_,_,_ in records])
            labels = dict(label=d['y'][ids].ravel(),ok=d['valid'][ids].ravel(),
                          group=np.repeat(d['group'][ids],80))
            temp = temperature(d['z'][ids,:,:,-1].reshape(-1,6),labels)
            config = dict(T=PARAMS['T']+[temp],beta=BETA,fit_count=int(ids.sum())*80,
                          components=PARAMS['components']+['anisodp'])
            (OUT/'candidates.json').write_text(json.dumps(config,indent=2)+'\n')
        np.savez(CACHE/(stage+'.npz'),**d)
        print(stage,len(data),np.bincount(d['group']),flush=True)
    seeds = np.concatenate(list(split.values()))
    assert seeds.shape==(816,80) and np.unique(seeds).size==seeds.size
    np.savez_compressed(OUT/'splits.npz',**split)
    (OUT/'development.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()
