"""Post hoc matched-action diagnostics. No training or threshold selection."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('b23')


def audit(s):
    x = np.loadtxt(ROOT/f'potential{s}.csv', delimiter=',', skiprows=1)
    log = np.genfromtxt(ROOT/f'{s}.csv', delimiter=',', names=True, dtype=None, encoding='utf8')
    result = []
    for j in (0,1):
        prev = log[(log['stage']==j)&(log['method']=='previous')]
        rows = []
        for h in (23,24,25):
            a = x[(x[:,1]==h)&(x[:,2]==j)].reshape(900,4-j,11)
            assert (a[:,:,0]==prev['seed'][:,None]).all()
            assert (np.diff(a[:,:,3],axis=1)>0).all()
            if j:
                assert (a[:,:,3]!=result_first[:,None]).all()
            else:
                result_first = prev['action']
            ok = a[:,:,5]%2
            g = a[:,:,7].astype('f')-a[:,:,8].astype('f')
            chosen = a[:,:,10]
            assert (chosen.sum(1)==1).all() and ((chosen*g).sum(1)==g.max(1)).all()
            mix = ok.min(1)!=ok.max(1)
            pair = ok[:,:,None]>ok[:,None,:]
            delta = g[:,:,None]-g[:,None,:]
            score = ((delta>0)+.5*(delta==0))*pair
            win = score.sum((1,2))[mix]/pair.sum((1,2))[mix]
            ref = prev['after']==prev['truth']
            assert (ref==(ok*(a[:,:,3]==prev['action'][:,None])).sum(1)).all()
            rows.append([mix.sum(),win.mean(),ok[mix].mean(),ref[mix].mean(),
                         (chosen*ok).sum(1)[mix].mean()])
        result.append(dict(zip(('mixed','pair_win','random','previous','value'),np.mean(rows,0).tolist())))
    return result


if __name__=='__main__':
    report = {s:audit(s) for s in (250000,251000,252000)}
    (ROOT/'within.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
