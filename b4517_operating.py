"""Descriptive operating counts on selected clocks, without changing eligibility.

The same preselected groups are retained. 'Both' counts feasible exits for
one packet. 'Affected' counts a group at most once across its eight decisions.
"""
import sys
import numpy as np
from b4517_review import ROOT,PAIRS,TYPES,CLOCKS,SCORE,checked,DP,MAIN,METHODS
from b4517_cloud import inputs,sha
from b4517_tables import CURRENT,PLUG,FISHER,PAIRED,W,write


def outcomes(condition,mask,book):
    file=ROOT/(condition+'_labels.npz')
    assert sha(file)==book['labels'][file.name]
    with np.load(file) as y,np.load(ROOT/(condition+'_potential.npz')) as d:
        truth=y['truth'][mask]
        replies=d['policies'][mask,:,:,METHODS.index(DP)]
        options=d['mask'][mask]
        result={}
        for name in ([W] if condition.endswith('W') else [MAIN,CURRENT,PLUG,FISHER,PAIRED]):
            slot=CLOCKS[condition[-1]].index(name)
            clk=d['choices'][mask,slot]
            assert np.isin(clk,[1,2]).all()
            i=np.arange(len(clk))
            feasible=options[i,clk]
            correct=truth[i,clk]
            assert ((feasible&(1<<correct))!=0).all()
            bad=replies[i,clk]!=correct[...,None]
            assert not bad[feasible!=3].any()
            assert list(bad.sum((0,1)))==book['conditions'][condition]['release']['errors'][slot][METHODS.index(DP)]
            result[name]=np.stack([feasible==3,bad[...,0],bad[...,1]],2)
    return result


def run(create):
    inputs()
    result=checked(ROOT/'results.json',SCORE)
    with np.load(ROOT/'design.npz') as f:
        mask=f['keep']
        assert mask.sum()==864
    records=[]
    for pop,laws in PAIRS.items():
        for field in TYPES:
            all_rows=[]
            for law in laws:
                for s in 'CJ':
                    p=law+field+s
                    both={**outcomes(p+'L',mask,result),**outcomes(p+'W',mask,result)}
                    all_rows.append(both)
            for name in [MAIN,CURRENT,PLUG,FISHER,PAIRED,W]:
                values=np.concatenate([d[name] for d in all_rows],axis=1)
                assert values.shape==(864,8,3)
                both,wrong,flip=values.transpose(2,0,1)
                affected=np.bincount(wrong.sum(1),minlength=9)
                assert affected.sum()==864 and np.dot(affected,np.arange(9))==wrong.sum()
                records.append(dict(cohort=pop,field=field,clock=name,n=both.size,
                        singleton=int((~both).sum()),both=int(both.sum()),errors=int(wrong.sum()),
                        expected_q05=f'{(19*wrong.sum()+flip.sum())/20:.2f}',
                        groups=int(len(both)),groups_with_a_singleton=int((~both).any(1).sum()),
                        affected=int(wrong.any(1).sum()),errors_per_group=' '.join(map(str,affected))))
    write('selected',records,create)
    print('B4517_SELECTED',len(records),sum(r['n'] for r in records))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Enable assertions and optionally --write')
    run(bool(sys.argv[1:]))
