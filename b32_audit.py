"""Post hoc ablations and extra paired holdout. No true position feeds the policy."""
import csv
import json
import numpy as np
from b31_scene import T,PERM,motion
from b31_observe import VISIBLE
from b32_reach import ROOT,read,STATIC,filter_paths,schedule,GRID
from b32_associate import track
from b322 import offset


def stress():
    rows = []
    for j in range(5):
        with np.load(ROOT/f'stress{j}.npz') as f:
            rows.append([f[k] for k in ('seed','params','label','amount','limits','observed','centers')])
    return [np.concatenate(v) for v in zip(*rows)]


def measure(o,x,params,y,amount):
    t = np.r_[T[VISIBLE],GRID]
    path = np.stack([motion(t,p,PERM[j]) for p,j in zip(params,y)])
    for i,v in enumerate(amount):
        path[i,10:,:,0] += offset(GRID,v)
    est = np.concatenate([o[...,:2].mean(2),x],1)
    gap = np.linalg.norm(est[:,:,:,None]-path[:,:,None],axis=-1)
    error = gap.min(-1)
    assert (np.diff(np.sort(gap.argmin(-1),axis=-1),axis=-1)>0).all()
    return dict(full_max=np.delete(error,[4,5],axis=1).max(),partial_max=error[:,4:6].max())


def check(name,o,x,params,y,amount,seed):
    z = measure(o,x,params,y,amount)
    report = {'errors':z}
    dev = json.loads((ROOT/'dev_grid.json').read_text())
    eight = next(item['ticks'] for item in dev if len(item['ticks'])==8)
    n = len(y)
    with (ROOT/f'check{name}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('family truth method ticks distance velocity survivor_bits hybrid'.split())
        for k in ('none','one','two','three','five','active','seven','eight','nine'):
            plan = np.tile(eight,(n,1)) if k=='eight' else schedule(x,k)
            u = track(o,x,plan)
            v = track(o,x,plan,True)
            allowed = filter_paths(o,x,plan)
            last = allowed[:,-1]
            single = last.sum(-1)==1
            hybrid = single&(v==last.argmax(1))
            data = dict(distance_wrong=int((u!=y).sum()),velocity_wrong=int((v!=y).sum()),
                        truth_removed=int((~allowed[np.arange(n),:,y]).any(1).sum()),
                        unique=int(single.sum()),unique_wrong=int((single&(last.argmax(1)!=y)).sum()),
                        hybrid=int(hybrid.sum()),hybrid_wrong=int((hybrid&(v!=y)).sum()))
            if k in ('five','nine'):
                for label,use_a,use_c in [('speed',False,False),('no_clearance',True,False)]:
                    ab = filter_paths(o,x,plan,use_a,use_c)
                    data[label] = int((ab[:,-1].sum(1)==1).sum())
            report[k] = data
            w.writerows(zip(seed,y,[k]*n,(2**plan).sum(1),u,v,last@(2**np.arange(6)),np.where(hybrid,v,-1)))
    return report


if __name__=='__main__':
    result = {}
    for s in (380000,390000):
        with np.load(ROOT/f'tracks{s}.npz') as d:
            result[str(s)] = check(s,*read(s),d['params'],d['label'],np.zeros((len(d['seed']),3)),d['seed'])
    seed,p,y,amt,lim,o,x = stress()
    for j,key in enumerate(('original','excursion')):
        result[key] = check(key,o,x[:,j],p,y,j*amt,seed)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,v in result.items():
        print(k,v['errors'],v['nine'])
        print([(a,b['velocity_wrong'],b['unique']) for a,b in v.items() if a!='errors'])
