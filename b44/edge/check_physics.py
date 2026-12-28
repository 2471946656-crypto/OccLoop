"""Score the physical pool on every recorded observation without loading neural weights."""
import json
import numpy as np
from occ_edge import ROOT,OccLoop

RECORDS = ROOT.parent/'mixture'


def main():
    solver = OccLoop('physical')
    assert not solver.layers
    results,weight = [],[]
    for j in range(192):
        with np.load(RECORDS/f'run{j:03d}.npz') as f:
            c = f['restored']
            x = np.concatenate([np.repeat(c[:,:11],4,axis=0),c[:,11:].reshape(-1,1,3,2)],1)
        out = solver.batch(x)
        results.append(out['class_id'].reshape(80,4))
        weight.append(out['weights'].reshape(80,4,16))
        if (j+1)%32==0:
            print(j+1,flush=True)
    pred = np.stack(results)
    with np.load(RECORDS/'policy.npz') as f:
        diff = pred!=f['prior_pool']
        gates = f['gate']
        released,truth = f['common'],f['truth']
        info = dict(trials=int(pred.size),physical_label_changes=int(diff.sum()),
                    changed_rows=np.argwhere(diff).tolist())
        for key,ids in [('unseen',slice(0,96)),('slip',slice(48,72)),
                        ('check',slice(96,128)),('recovery',slice(128,160)),('repeat',slice(160,192))]:
            keep = released[ids]
            original = pred[ids][keep]
            learned = gates[ids][keep]
            y = truth[ids][keep,None]
            info[key] = dict(disagreements=int((original!=learned).sum()),
                              changed_to_correct=int(((original!=y)&(learned==y)).sum()),
                              changed_to_wrong=int(((original==y)&(learned!=y)).sum()),
                              mean_physical_weights=np.stack(weight)[ids][keep].mean((0,1)).tolist())
    (ROOT/'physical.json').write_text(json.dumps(info,indent=2)+'\n')
    print('differences',info['physical_label_changes'])


if __name__=='__main__':
    main()
