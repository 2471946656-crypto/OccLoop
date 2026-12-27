"""Post hoc opportunities. Never used to select actions."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('b26')


def audit(s):
    with np.load(ROOT/f'cache{s}_0.npz') as f:
        y = f['y']
        twins = f['twins']
    z = []
    for r in range(4):
        with np.load(ROOT/f'cache{s}_{r}.npz') as f:
            z.append(f['out'][:,0])
    z = np.stack(z)
    hits = z.argmax(-1)==y[None,:,None]
    count = hits.sum(0)
    i = np.arange(len(y))
    log = np.genfromtxt(ROOT/f'{s}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    total = []
    for seed in (23,24,25):
        with np.load(ROOT/f'prediction{s}_{seed}.npz') as f:
            a,b = f['original'],f['chosen']
        old = count[i,a]
        chosen = count[i,b]
        fail = old==0
        can = fail&(count.max(1)>=3)
        high = ((z[:,i,a].max(-1)>=.9)&~hits[:,i,a]).any(0)
        mask = high&fail
        out = log[log['method']==f'both{seed}'].reshape(4,-1)
        success = (out['guess']==y[None]).sum(0)
        total.append([fail.sum(),can.sum(),(can&(chosen>=3)).sum(),((old>=3)&(chosen==0)).sum(),
                      high.sum(),mask.sum(),(mask&twins).sum(),(mask&(count.max(1)>0)).sum(),
                      (mask&can).sum(),(mask&(chosen>=3)).sum(),(mask&(success>=3)).sum(),
                      (can&(a!=b)).sum(),(count[can&(a!=b)]>=3).sum()/3,
                      (mask&can&(a!=b)).sum()])
    names = 'persistent opportunity rescued harmed high_any high_persistent high_twins high_can_once high_can_three high_switched_three high_final_three attempted chance high_attempted'.split()
    return dict(zip(names,np.mean(total,0).tolist()))


if __name__=='__main__':
    report = {s:audit(s) for s in (280000,281000,282000)}
    report['sum'] = {k:sum(d[k] for d in report.values()) for k in report[280000]}
    (ROOT/'opportunities.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['sum'])
