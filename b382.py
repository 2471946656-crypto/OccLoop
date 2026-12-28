"""Frozen dropout replay and a future-only counterexample."""
from b38 import (np,ROOT,FUTURE,torch,restore,signals,temporal,episodes,SCENES,json,
                 csv,initial,witness,process,report,FIELDS)
from b38_bank import Path,ProcessPoolExecutor,sys,build,PERM,render
from b31_scene import sample

EXTRA = range(52,64)


def ambiguity():
    with np.load(ROOT/'run52.npz') as f:
        h = f['hom']
    frames,params = [],[]
    for seed in range(23000000,23000060):
        p,_,_ = sample(seed,1,True)
        imgs = np.stack([render(seed,p,perm,True,h,True,FUTURE) for perm in PERM])
        assert np.all(imgs==imgs[:1])
        frames.append(imgs)
        params.append(p)
    np.savez_compressed(ROOT/'symmetry.npz',frames=frames,params=params,hom=h,perm=PERM)


def run():
    torch.set_num_threads(2)
    experts,nets,cal = restore()
    groups = {key:{s:[] for s in SCENES} for key in ('full','missing')}
    with (ROOT/'follow.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['condition','run','scene','step','seed',*FIELDS])
        for j in EXTRA:
            obs = initial(j)
            raw = signals(obs,experts)
            seq = [(s,idx,temporal(tuple(x[idx] for x in raw),nets,cal['coeff'])[0])
                   for s,idx in zip(SCENES,episodes(j))]
            archive = dict(ticks=obs[1],points=obs[2],left=raw[1],right=raw[2])
            for key,group in groups.items():
                audit = witness(obs,j,True,key=='missing')
                archive.update({key+'_'+k:v for k,v in audit.items()})
                for s,idx,pred in seq:
                    decisions = process(pred,{k:v[idx] for k,v in audit.items()})
                    with np.load(ROOT/f'run{j}.npz') as f0:
                        y,seed = f0['label'][idx],f0['seed'][idx]
                    rows = np.column_stack([y,decisions])
                    group[s].append(rows)
                    out.writerows(([key,j,s,i,u,*r] for i,(u,r) in enumerate(zip(seed,rows))))
            np.savez_compressed(ROOT/f'checks{j}.npz',**archive)
    results = {}
    for key,group in groups.items():
        group['stable'] = [np.concatenate([a,b]) for a,b in zip(group['helpful'],group['misleading'])]
        results[key] = {k:report(rows) for k,rows in group.items()}
        for s in ('stable','drift','rapid'):
            r = results[key][s]
            print(key,s,[r['errors'][m] for m in FIELDS[1:9]],r['fixed'],r['spoiled'],
                  r['still_wrong'],r['saved_primary'],r['precision'],r['recall'])
    (ROOT/'follow.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(build,[(j,Path(sys.argv[1])) for j in EXTRA]))
    ambiguity()
    run()
