"""Post hoc 2x2x2 paired replay of transfer seeds. No model or cutoff changes."""
from b34 import load, sensor, predict, memory, Gate, torch, json, csv, NAMES, ROOT, np
from b34_bank import (sample,render,PERM,GRID,cameras,extract,Path,sys,ProcessPoolExecutor,
                      centers,perturb,offset,wave,alternate)


def build(job):
    independent,sine,j,edge = job
    h = cameras(edge)
    inv = np.linalg.inv(h)
    rows = []
    for seed in range(490000+120*j,490120+120*j):
        p,_,_ = sample(seed,independent,True)
        label = np.random.default_rng(seed+990000).integers(6)
        perm = PERM[label]
        a,lim = (alternate if sine else perturb)(seed,p,perm)
        delta = wave(GRID)*a if sine else offset(GRID,a)
        main = render(seed,p,perm,True,h,True)
        extra = render(seed,p,perm,True,h,True,GRID,delta)
        rows.append((seed,label,p,a,lim,extract(main,h),[centers(f,inv) for f in extra],
                     np.concatenate([main,extra])))
    keys = 'seed label params amount limits observed centers frames'.split()
    np.savez_compressed(ROOT/f'{code(independent,sine)}_{j}.npz',hom=h,**dict(zip(keys,map(np.stack,zip(*rows)))))


def code(i,s):
    return 490000 if i and s else f'paired{i}{s}'


def read(i,s):
    if i and s:
        return load(490000)
    rows = []
    for j in range(5):
        with np.load(ROOT/f'{code(i,s)}_{j}.npz') as f:
            np.testing.assert_array_equal(f['seed'],np.arange(490000+j*120,490120+j*120))
            rows.append([f[k] for k in ('observed','centers','label')])
    z,x,y = map(np.concatenate,zip(*rows))
    return z[...,:2].mean(2).astype(float),x,y


def audit():
    net = memory()
    gate = Gate()
    gate.load_state_dict(torch.load(ROOT/'gate.pt',weights_only=True))
    gate.eval()
    cuts = np.array(json.loads((ROOT/'cuts.json').read_text()))[2]
    ref = load(490000)[2]
    results = {}
    with (ROOT/'paired.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('condition seed truth dp_weight method pred confidence released'.split())
        for i,s in [(0,0),(0,1),(1,0),(1,1)]:
            z,x,y = read(i,s)
            np.testing.assert_array_equal(y,ref)
            for noise in (0,1):
                key = f'{i}{s}{noise}'
                t,p = sensor(x,2,490000,noise)
                pred,c,w = predict(net,gate,z,t,p)
                keep = c>=cuts
                stats = {}
                for j,name in enumerate(NAMES):
                    err = pred[:,j]!=y
                    stats[name] = [int((err&keep[:,j]).sum()),int(keep[:,j].sum()),int(err.sum())]
                    out.writerows(zip([key]*600,np.arange(490000,490600),y,w,[name]*600,
                                      pred[:,j],c[:,j],keep[:,j].astype(int)))
                stats['mean_dp_weight'] = float(w.mean())
                results[key] = stats
                print(key,stats,flush=True)
    (ROOT/'paired.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(build,[(i,s,j,Path(sys.argv[1])) for i,s in [(0,0),(0,1),(1,0)] for j in range(5)]))
    audit()
