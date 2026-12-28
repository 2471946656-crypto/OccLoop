"""Secondary single-frame consistency scores with a fresh calibration split."""
import sys
import json
import numpy as np
from b451_fit import read
from b451_score import infer,BASE,DOMAINS,PAIRS,set_counts,point_counts,excluded


def components(cache,cfg):
    pred = infer(cache,cfg)
    raw = cache[0][:,:,1:7,:,int(cfg['index'])]
    return dict(dp=pred['dp'][:,:,1:7],learned=pred['learned'][:,:,1:7],
                absolute=np.where(pred['valid'][:,:,1:7,None],raw,0.))


def scores(base,denom):
    scaled = {k:v/denom[k] for k,v in base.items()}
    for key in ('dp','learned'):
        scaled[key+'_abs'] = np.maximum(scaled[key],scaled['absolute'])
    return scaled


def true_scores(z,y):
    return {k:np.take_along_axis(v,y[:,None,None,None],axis=3).max((1,2,3)) for k,v in z.items()}


def fit(cfg):
    train,y = read('train')
    raw = true_scores(components(train,cfg),y)
    scale = {k:float(np.quantile(val,.975,method='higher')) for k,val in raw.items()}
    assert min(scale.values())>0
    new,y = read('guard')
    actual = true_scores(scores(components(new,cfg),scale),y)
    cut = {k:float(np.sort(val)[190]) for k,val in actual.items()}
    np.savez_compressed(BASE/'guard_cal.npz',**actual)
    (BASE/'guard.json').write_text(json.dumps(dict(denom=scale,cut=cut),indent=1)+'\n',encoding='utf8')


def evaluate(cfg):
    extra = json.loads((BASE/'guard.json').read_text(encoding='utf8'))
    fixed = {}
    tables = {}
    for d in DOMAINS:
        cache,y = read(d)
        vals = scores(components(cache,cfg),extra['denom'])
        with np.load(BASE/f'{d}.npz') as src:
            np.testing.assert_array_equal(src['truth'],y)
            keep = src['keep']
            dp = np.where(src['valid'][:,:,7:],src['dp'][:,:,7:].argmin(3),-1)
        result = {}
        masks = {}
        for k,val in vals.items():
            ok = val<=extra['cut'][k]
            union = ok[:,:,PAIRS[:,0]]|ok[:,:,PAIRS[:,1]]
            point = np.where(union.sum(3)==1,union.argmax(3),dp)
            if d=='T':
                fixed[k] = excluded(ok,y).any((1,2))
            if d=='H':
                assert not np.any(excluded(union,y).any((1,2))&~fixed[k])
            result[k] = dict(primary=set_counts(union[keep,:,:1],y[keep]),
                            menu=set_counts(union[keep],y[keep]),all=set_counts(union,y),
                            point=point_counts(point[keep,:,:1],dp[keep,:,:1],y[keep]),
                            all_tick_failures=int(excluded(ok[keep],y[keep]).any((1,2)).sum()),
                            empty_branches=int((ok[keep].sum(3)==0).sum()))
            masks[k] = ok
        np.savez_compressed(BASE/f'guard_{d}.npz',**masks)
        tables[d] = result
        print(d,flush=True)
    (BASE/'supplement.json').write_text(json.dumps(tables,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    with np.load(BASE/'frozen.npz') as frozen:
        params = dict(frozen)
    {'fit':fit,'test':evaluate}[sys.argv[1]](params)
