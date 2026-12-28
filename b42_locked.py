"""Audit with camera-, frame- and pixel-indexed common random numbers."""
import hashlib
from b42_bank import ROOT,TEST,ProcessPoolExecutor,np,images,PERMS,extract,sequence
from b423_bank import IDS,trajectory,IDX,fill


def render(j):
    first = j in TEST
    file = f'run{j:02d}' if first else f'transfer{j}'
    with np.load(ROOT/f'{file}.npz') as src:
        data = {k:src[k] for k in src.files if k!='frames'}
    centers,hashes = [],[]
    for i,s in enumerate(data['seed']):
        h = data['hom'][i]
        poly = data['poly'][i,:data['vertices'][i]]
        y = PERMS[3][data['truth'][i]]
        if first:
            pair = [images(s,p,y,h,poly,True,locked=True)[0] for p in data['params'][i]]
            np.testing.assert_array_equal(pair[0][:10],pair[1][:10])
            frames = np.stack(pair)
            centers.append([extract(f,h,3)[0] for f in pair])
        else:
            params = (data['params'][i],data['amplitude'][i],int(data['kind']))
            frames = images(s,params,y,h,poly,True,trajectory,locked=True)[0][IDX]
            c = extract(frames,h,3)[0]
            centers.append(fill(c,frames,h))
        hashes.append(hashlib.sha256(frames.tobytes()).hexdigest())
    np.savez_compressed(ROOT/f'locked{j}.npz',centers=centers,sha256=hashes)
    if j%4==3:
        print(j,flush=True)


def evaluate():
    from b42 import summarize,json,torch,select
    from b41 import outcomes
    from b423 import stats,compare,dp
    torch.set_num_threads(2)
    report = {}
    for name,ids in [('primary',TEST),('transfer',IDS)]:
        rows = []
        model = json.loads((ROOT/('models.json' if name=='primary' else 'weights.json')).read_text())
        with np.load(ROOT/('policy.npz' if name=='primary' else 'transfer_policy.npz')) as src:
            truth,common,seed = src['truth'],src['common'],src['seed']
        for j in ids:
            with np.load(ROOT/f'locked{j}.npz') as f:
                c = f['centers']
            if name=='primary':
                z = c[np.arange(len(c)),sequence(j)]
                a,d = select(z[:,:5],z[:,10],model)
                rows.append(dict(pred=outcomes(z),**a,**d))
            else:
                pred = dict(split=dp(c),**compare(c,model))
                rows.append({k:v.reshape(-1,4) for k,v in pred.items()})
        b = {k:np.stack([row[k] for row in rows]) for k in rows[0]}
        b.update(seed=seed,truth=truth,common=common)
        np.savez_compressed(ROOT/f'locked_{name}.npz',**b)
        report[name] = summarize(b) if name=='primary' else stats(b,slice(None))
        print(name,[(k,v['errors']) for k,v in report[name]['results'].items()],flush=True)
    (ROOT/'locked.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    import sys
    if '--render' in sys.argv:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(render,[*TEST,*IDS]))
    evaluate()
