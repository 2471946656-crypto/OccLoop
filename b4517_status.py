"""B45.17 post-score diagnostic. A false report is not a reversed image.

Use only the frozen main schedule and three registered decoding policies.
The two columns resolve the same query, on exactly the same image packet.
Keep all eight outcomes of a released group together for a burst fault.
"""
from itertools import combinations
import sys
import numpy as np
from b4517_cloud import inputs,sha,ROOT,DP,MAIN
from b4517_review import SCORE,checked
from b4517_tables import write

METHODS=(DP,'one_pair','one_blind')
same=np.testing.assert_array_equal


def interval(paired,budget):
    """Min/max sums when exactly budget groups use column 1, the rest column 0."""
    a=np.asarray(paired)
    if (a.ndim!=2 or a.shape[1]!=2 or a.dtype.kind not in 'iu'
            or not isinstance(budget,(int,np.integer)) or not 0<=budget<=len(a)):
        raise ValueError('Need two integer outcomes per group and a feasible count')
    a=a.astype(np.int64)
    shift=np.sort(a[:,1]-a[:,0])
    total=int(a[:,0].sum())
    lo=total+int(shift[:budget].sum())
    hi=total+int(shift[::-1][:budget].sum())
    # A second computation with no ranking, only one extra count per changed group.
    inf=1+int(np.abs(a).sum())
    low=np.full(budget+1,inf,dtype=np.int64)
    high=-low
    low[0]=high[0]=0
    for n,(keep,flip) in enumerate(a,1):
        j=min(n,budget)
        if j==n:
            low[j]=low[j-1]+flip
            high[j]=high[j-1]+flip
            j-=1
        low[1:j+1]=np.minimum(low[1:j+1]+keep,low[:j]+flip)
        high[1:j+1]=np.maximum(high[1:j+1]+keep,high[:j]+flip)
        low[0]+=keep
        high[0]+=keep
    assert lo==low[-1]<=high[-1]==hi
    return lo,hi


def small():
    a=np.array([[2,1],[-1,-1],[2,-4],[0,0],[1,2],[0,1],[2,1]])
    for k in range(len(a)+1):
        results=[sum(row[int(i in c)] for i,row in enumerate(a))
                 for c in combinations(range(len(a)),k)]
        assert interval(a,k)==(min(results),max(results))


def decisions(key,ledger,result,keep,order):
    release=result['conditions'][key]['release']
    name=key+'_labels.npz'
    assert sha(ROOT/name)==result['labels'][name]
    slot=ledger['clocks']['L'].index(MAIN)
    idx=[ledger['methods'].index(p) for p in METHODS]
    row=np.flatnonzero(keep)
    with np.load(ROOT/(key+'_potential.npz')) as d,np.load(ROOT/name) as y:
        clock=d['choices'][row,slot]
        assert np.isin(clock,(1,2)).all()
        plans=order[clock]
        different=np.take_along_axis(y['different_pixels'][row],plans,axis=1).sum(1)
        same_image=different==0
        same(same_image,clock!=(1 if key[0]=='F' else 2))
        assert same_image.sum()==len(row)-release['hits'][slot]
        t=y['truth'][row,clock]
        assert (t.sum(1)==1).all()
        mask=d['mask'][row,clock]
        address=d['address'][row,clock]
        assert np.isin(address,range(4)).all()
        same(address[same_image,0],address[same_image,1])
        action=d['policies'][row,clock][:,:,idx]
        assert action.shape==(864,2,3,2) and np.isin(action,[0,1]).all()
        assert ((mask[...,None,None]&(1<<action))!=0).all()
        same(action[same_image,0],action[same_image,1])
        same(action[:,:,2,0],action[:,:,2,1])
        wrong=action!=t[...,None,None]
        assert not wrong[mask!=3].any()
        assert (wrong[same_image].sum(1)==1).all()
        same(wrong.sum((0,1)),np.array(release['errors'][slot])[idx])
        return wrong,same_image


def summarize(bad,unseen):
    # [group, motion and rig, world, reply]
    assert bad.shape==(864,4,2,2) and unseen.shape==(864,4)
    base,flip=bad[...,0],bad[...,1]
    same(base[unseen].sum(1),np.ones(int(unseen.sum()),int))
    harm=int((~base&flip).sum())
    help_=int((base&~flip).sum())
    changed=int((base!=flip).sum())
    assert harm+help_==changed
    total=bad.sum((1,2))
    correct_report,false_report=map(int,total.sum(0))
    assert correct_report+harm-help_==false_report
    forced=int(unseen.sum())
    assert int(base[~unseen].sum())==correct_report-forced
    assert int(flip[~unseen].sum())==false_report-forced
    assert (base[unseen]!=flip[unseen]).sum()%2==0
    tied_swaps=int((base[unseen]!=flip[unseen]).sum()//2)
    k=len(total)//20
    lo,hi=interval(total,k)
    assert lo>=forced
    return dict(groups=len(total),packets=base.size,identical_pairs=forced,
                errors_report0=correct_report,errors_report1=false_report,
                errors_on_distinct=correct_report-forced,
                changed=changed,fixed_by_false=help_,broken_by_false=harm,
                swapped_identical_pairs=tied_swaps,
                expected_q05=f'{(19*correct_report+false_report)/20:.2f}',
                burst_groups=k,min_errors=lo,max_errors=hi),total


def compare(a,b):
    # Positive means more mistakes by a. Both see the same faulty groups.
    v=a.astype(int)-b.astype(int)
    lo,hi=interval(v,len(v)//20)
    zero,one=map(int,v.sum(0))
    return dict(extra_report0=zero,extra_report1=one,extra_expected_q05=f'{(19*zero+one)/20:.2f}',
                burst_groups=len(v)//20,min_extra=lo,max_extra=hi)


def main(create):
    small()
    ledger=inputs()
    result=checked(ROOT/'results.json',SCORE)
    assert ledger['methods']==result['methods'] and ledger['clocks']==result['controllers']
    assert result['q_percent']==[0,5]
    with np.load(ROOT/'design.npz') as f:
        keep,order=f['keep'],f['select']
        seed=f['seed'][keep]
    rows,contrasts,values=[],[],[]
    for cohort,laws in [('FD',['F','D']),('T',['FT','DT'])]:
        for field in 'GTXH':
            parts=[decisions(law+field+state+'L',ledger,result,keep,order)
                   for law in laws for state in 'CJ']
            bad,unseen=[np.stack(x,axis=1) for x in zip(*parts,strict=True)]
            group=[]
            for i,name in enumerate(METHODS):
                info,total=summarize(bad[...,i,:],unseen)
                if name=='one_blind':
                    assert info['changed']==0 and info['min_errors']==info['max_errors']
                rows.append(dict(cohort=cohort,field=field,decoder=name,**info))
                values.append(total)
                group.append(total)
            for i,j in [(1,0),(1,2),(0,2)]:
                info=compare(group[i],group[j])
                contrasts.append(dict(cohort=cohort,field=field,left=METHODS[i],right=METHODS[j],**info))
                if i==1:
                    match,=[r for r in result['tests'] if r['candidate']==[field,'L',MAIN,METHODS[i]]
                            and r['base']==[field,'L',MAIN,METHODS[j]] and r['cohort']==cohort]
                    assert info['extra_report0']==match['errors'][0]-match['errors'][1]
    assert len(rows)==len(contrasts)==24
    path=ROOT/'status-by-group.npz'
    data=dict(seed=seed,errors=np.stack(values).astype('i1'))
    assert data['errors'].shape==(24,864,2) and data['errors'].max()<=8
    if create and not path.exists():
        with path.open('xb') as f:
            np.savez_compressed(f,**data)
    with np.load(path,allow_pickle=False) as f:
        assert set(f)==set(data)
        for key,x in data.items():
            same(f[key],x)
    write('status',rows,create)
    write('status-paired',contrasts,create)
    print('B4517_STATUS',len(rows),sum(r['packets'] for r in rows),len(contrasts),sha(path))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Enable assertions, optionally use --write')
    main(bool(sys.argv[1:]))
