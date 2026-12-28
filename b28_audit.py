"""Post hoc decomposition of changes to release errors from raw decision logs."""
import json
import numpy as np
from pathlib import Path

ROOT = Path('b28')


def audit(s):
    log = np.genfromtxt(ROOT/f'{s}.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
    def values(k):
        v = log[log['method']==k]
        bad = np.stack([v[f'g{i}']!=v['truth'] for i in range(4)])
        accept = np.stack([v[f'release{i}']==1 for i in range(4)])
        return v,bad,accept
    result = {}
    for ref,k in [('base','auto'),('base','net'),('b27','net')]:
        x,old,a = values(ref)
        y,new,b = values(k)
        for col in ('seed','scene','truth'):
            np.testing.assert_array_equal(x[col],y[col])
        common = a&b
        rows = dict(dropped=(a&~b),dropped_wrong=(a&~b&old),added_wrong=(b&~a&new),
                    fixed=(common&old&~new),broken=(common&~old&new),old_wrong=a&old,new_wrong=b&new,
                    new_on_old=a&new,old_on_new=b&old)
        v = {name:mask.sum().item()/12 for name,mask in rows.items()}
        assert abs(v['old_wrong']-v['new_wrong']-v['fixed']+v['broken']-v['dropped_wrong']+v['added_wrong'])<1e-8
        result[ref+'_to_'+k] = v
    return result


if __name__=='__main__':
    data = {s:audit(s) for s in (300000,301000,302000)}
    total = {k:{j:sum(v[k][j] for v in data.values()) for j in row} for k,row in data[300000].items()}
    data['total'] = total
    (ROOT/'release.json').write_text(json.dumps(data,indent=2)+'\n')
    print(total)
