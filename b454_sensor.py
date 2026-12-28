"""Check the conditional noisy-position test on archived B45.2 observations."""
import json
import numpy as np
from b452_grid import SCENES,LAWS,V,TIMES,P,file
from b454_budget import check,minimum,grid,dense_minimum,shortest,feasible_graph
from b454_audit import ROOT,sequence,PATH,ARCHIVE


def scene(obs,true,labels,error):
    true = np.broadcast_to(true[:,None],obs.shape).reshape(-1,4,3,2)
    labels = np.repeat(labels,2,axis=0)
    obs = obs.reshape(-1,4,3,2)
    valid = np.isfinite(obs).all((1,2,3))
    dist = np.linalg.norm(obs[:,:,None]-true[:,:,P],axis=-1).max(3).min(2)
    assumed = (dist<=error+1e-10).all(1)
    answer = np.full((len(obs),3),-1)
    bad = 0
    for j in np.flatnonzero(valid):
        z = check(obs[j],TIMES[[4,10,11,5]],V,error)
        if z['status']=='unique':
            answer[j] = z['exit_to_entry']
        if z['status']=='infeasible':
            bad += 1
    ok = (answer[:,0]>=0)
    wrong = ok&(answer!=labels).any(1)
    assert not np.any(wrong&assumed)
    return dict(total=len(obs),premise_met=int(assumed.sum()),unique=int(ok.sum()),
                unique_wrong=int(wrong.sum()),unique_premise_met=int((assumed&ok).sum()),
                unique_wrong_premise_met=int((assumed&wrong).sum()),infeasible=bad,
                missing=int((~valid).sum()))


def assess(law):
    blocks = []
    for j in range(20):
        with np.load(file(law,j)) as f:
            keep = f['keep']
            blocks.append((f['restored'][keep],f['actual'][keep],P[f['truth'][keep]]))
    x,actual,y = map(np.concatenate,zip(*blocks))
    actual = actual[:,[4,10,11,5]]
    # Exact points are already in physical ID order. Ground truth is the identity.
    perfect = np.tile(np.arange(3),(len(actual),1))
    data = dict(exact=scene(np.repeat(actual[:,None],2,1),actual,perfect,0.))
    for j,name in enumerate(SCENES):
        obs = x[:,[4,10+4*j,11+4*j,5,4,12+4*j,13+4*j,5]].reshape(len(y),2,4,3,2)
        data[name] = {str(e):scene(obs,actual,y,e) for e in (0.,.030)}
    return data


def planner(name,archive):
    # Independently compare the linear scan with the full graph on every released record.
    counts = dict(unique=0,ambiguous_even_dense=0)
    total = 0
    for raw,keep,seed,gap,_ in sequence(archive,name):
        for start in range(0,len(raw),32):
            batch = raw[start:start+32][keep[start:start+32],4:5+gap]
            if not len(batch):
                continue
            cap = np.linalg.norm(np.diff(batch,axis=1),axis=-1).max((1,2))
            g = grid(batch)
            hops = shortest(feasible_graph(*g,cap))
            for x,v,n in zip(batch,cap,hops):
                out = minimum(x,np.arange(len(x)),v)
                counts[out['status']] += 1
                total += 1
                if n<0:
                    assert out['exit_witnesses'][0]!=out['exit_witnesses'][1]
                else:
                    assert out['interiors']==n
                    assert out['exit_to_entry']==list(range(x.shape[1]))
    return dict(total=total,**counts)


if __name__=='__main__':
    stats = {k:assess(k) for k in LAWS}
    for name,archive in [('trios',PATH),('zef',ARCHIVE)]:
        stats[name] = planner(name,archive)
        print(name,stats[name],flush=True)
    (ROOT/'sensor.json').write_text(json.dumps(stats,indent=1)+'\n',encoding='utf8')
