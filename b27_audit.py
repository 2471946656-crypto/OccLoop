"""Post hoc: conditional opportunity scores, matched chance and transitions."""
import json
import numpy as np
from b23_eval import auc
from b27_bank import ROOT,TEST,N
from b27_model import SEEDS


def audit(s):
    records = np.genfromtxt(ROOT/f'{s}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    rows = []
    idx = np.arange(N)
    with np.load(ROOT/f'scores{s}.npz') as scores:
        for seed in SEEDS:
            v = records[(records['seed']==seed)&(records['policy']=='both3')]
            n = np.stack([v[f'n{i}'] for i in range(4)],1)
            a,b = v['original'],v['chosen']
            old,new = n[idx,a],n[idx,b]
            fail = old==0
            opp = fail&(n.max(1)>=3)
            cond = scores[f'prob{seed}'][:,1:]
            score = cond[:,2]/cond.sum(1)
            change = a!=b
            chance = (n[opp&change]>=3).sum()/3
            rows.append(dict(conditional_auc=auc(score[fail],opp[fail]),attempt=(opp&change).sum(),
                             random_rescue=chance,rescue=(opp&(new>=3)).sum(),
                             harm=((old>=3)&(new==0)).sum(),any_repair=(fail&(new>0)).sum(),
                             any_new=((old>0)&(new==0)).sum(),
                             changed_good=((new>old)&change).sum(),changed_bad=((new<old)&change).sum()))
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}


if __name__=='__main__':
    d = {s:audit(s) for s in TEST}
    d['total_counts'] = {k:sum(v[k] for v in d.values()) for k in d[TEST[0]] if k!='conditional_auc'}
    (ROOT/'audit.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)
