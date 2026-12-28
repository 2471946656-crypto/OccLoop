"""Check the label-free interface against archived predictions; save examples.

Post-hoc illustrations only. No alternative fitting, inference or selection
rule depends on the outcomes. All 4,080 carriers are replayed, including
the 10% outside the common release mask.
"""
import json
import numpy as np
from b4513_grid import ROOT, TIMES, save
from b4513_data import PICK
from b4513_predict import inspect, predict

OUT = ROOT/'guard'


def packet(x):
    return dict(times=TIMES.tolist(),centers=x.tolist())


def replay(law,example,meta):
    # Build observed inputs first. Do not load truth, family, mask or
    # treatment label into the predictor.
    xs,ms,rs = [],[],[]
    for path in sorted((OUT/'bank').glob(f'test_{law}_*.npz')):
        with np.load(path) as bank:
            x = bank['restored'][:,PICK]
        mask,route = inspect(x.reshape(-1,9,2,2),True)
        xs.append(x)
        ms.append(mask.reshape(-1,7))
        rs.append(route.reshape(-1,7))
    m,r = np.concatenate(ms),np.concatenate(rs)
    with np.load(OUT/f'{law}.npz') as a:
        classic,profile = (a['answers'][:,:,meta['methods'].index(k)]
                           for k in ('classic','profile_dp'))
        np.testing.assert_array_equal(m,a['masks'][:,:,0])
        np.testing.assert_array_equal(r,a['routes'][:,:,1])
        if (r<0).any():
            raise ValueError('Benchmark has rows with no route')
        np.testing.assert_array_equal(r%2,profile)
        if example is not None:
            # First released clean row matching each explanatory case.
            y = a['truth']
            if example=='unique':
                chosen = m==1+y
            elif example=='rescue':
                chosen = (classic!=y)&(profile==y)&(m==3)
            elif example=='boundary':
                chosen = (profile!=y)&(a['masks'][:,:,1]==2-y)&(m==3)
            else:
                raise ValueError(example)
            i = int(np.flatnonzero((chosen&a['keep'])[:,0])[0])
            p = packet(np.concatenate(xs)[i,0])
            save(OUT/(example+'.json'),p)
            row = dict(example=example+'.json',law=law,case='clean',row=i,
                       seed=int(a['seed'][i,0]),truth=int(y[i,0]),
                       classic=int(classic[i,0]),old_full_mask=int(a['masks'][i,0,1]),
                       result=predict(p,True))
        else:
            row = None
    return dict(records=int(m.size),counts=np.bincount(m.ravel(),minlength=5).tolist(),
                mask_diffs=0,route_diffs=0,choice_diffs=0),row


def main():
    meta = json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    examples = dict(R='unique',S='rescue',L='boundary')
    rows,log = {},{}
    for law in 'RBUXSJL':
        log[law],entry = replay(law,examples.get(law),meta)
        if entry:
            rows[examples[law]] = entry
    n = sum(row['records'] for row in log.values())
    if n!=28560:
        raise ValueError('Incomplete replay')
    with np.load(ROOT/'twins.npz') as f:
        p = packet(f['centers'])
        save(OUT/'same_views.json',p)
        rows['twins'] = dict(example='same_views.json',outside_evaluation=True,
                             possible_truths=f['truth'].tolist(),result=predict(p,True))
    report = dict(replayed=n,by_law=log,posthoc_examples=rows)
    save(OUT/'examples.json',report)
    print('observations, masks, routes and choices replayed:',n)
    for k,row in rows.items():
        print(k,row)


if __name__=='__main__':
    main()
