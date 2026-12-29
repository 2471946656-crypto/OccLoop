"""Supplementary diagnostic. Count mistakes if a turn preference became a hard rejection."""
import csv, json, io
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'spectrum'
SCORE='2bd953743539cf64cdb69cc53b53738f37b4e9e91fad9b6077f97ded507b5c5c'
ARMS={'W':'balance_between16','L':'shared_logit48'}
CUTS=[('retained',0),('rate',8),('two_turns',4),('one_turn',2),('no_turn',1)]
same=np.testing.assert_array_equal


def get(name,hashes):
    path=ROOT/name
    content=path.read_bytes()
    if sha256(content).hexdigest()!=hashes[name]:
        raise ValueError('Changed evidence '+name)
    return content


def file(name,rows):
    target=ROOT/(name+'.csv')
    assert all(len(r)==len(rows[0]) for r in rows)
    f=io.StringIO(newline='')
    csv.writer(f,lineterminator='\n').writerows(rows)
    saved=f.getvalue().encode()
    if target.exists():
        assert target.read_bytes()==saved
    else:
        target.write_bytes(saved)
    print(target.name,len(rows)-1)


def case(key,doc,checks):
    arm=key[-1]
    policy=doc['methods'].index('one_guard_dp')
    parent=doc['methods'].index('guard_dp')
    col=doc['controllers'][arm].index(ARMS[arm])
    raw=get(key+'_potential.npz',checks)
    truth=get(key+'_labels.npz',doc['labels'])
    with np.load(io.BytesIO(raw)) as p,np.load(io.BytesIO(truth)) as t:
        selected=p['choices'][:,col]
        rows=np.arange(len(selected))
        idx=(rows,selected)
        output=dict(y=t['truth'][idx],reference=t['true_paths'][idx],mask=p['mask'][idx],
                    feasible=(p['cuts'][idx]&3)==0,angular=p['angular'][idx],
                    safe=p['safe'][idx],reply=p['replies'][idx][...,1],
                    dp=p['policies'][idx][...,policy,:],base=p['policies'][idx][...,parent,:],
                    missed=np.repeat((selected!= (1 if key.startswith('F') else 2))[:,None],2,1))
        assert np.isin(selected,[1,2]).all()
        return output


def exits(retain):
    return retain[...,::2].any(-1).astype(int)+2*retain[...,1::2].any(-1)


def tally(row,heading,variants,sequence):
    y=row['y']
    safe=row['safe']
    mask=row['mask']
    ref=row['reference']
    one=row['reply']
    dp=row['dp']
    old=row['base']
    wrong=dp[...,0]!=y
    assert y.ndim==2 and y.shape[1]==8
    assert row['angular'].shape==ref.shape==(*y.shape,24)
    assert ref.any(2).all() and np.isin(y,[0,1]).all()
    same(exits(row['feasible']),mask)
    same(dp,np.where(one[...,None]>=0,one[...,None],old))
    before=None
    layers={}
    for name,bit in CUTS:
        keep=row['feasible'].copy()
        if bit:
            keep&=(~safe[...,None])|((row['angular']&bit)!=0)
        if before is not None:
            assert not (keep&~before).any()
        before=keep
        m=exits(keep)
        layers[name]=m
        singleton=(m==1)|(m==2)
        empty=m==0
        removed=(ref&~keep)
        lost=(m&(1<<y))==0
        assert (lost==(empty|(singleton&(m!=1+y)))).all()
        if name=='one_turn':
            same(one,np.where((mask==3)&singleton,m-1,-1))
        variants.append([*heading,name,len(y),y.size,(~safe).sum(),singleton.sum(),(m==3).sum(),
                         empty.sum(),(singleton&lost).sum(),lost.sum(),lost.any(1).sum(),
                         removed.sum(),removed.any(2).sum(),removed.any((1,2)).sum(),
                         singleton.any(1).sum(),np.logical_and(singleton,lost).any(1).sum()])
    only=one>=0
    strata={
        'physical':np.isin(mask,[1,2]),
        'rate_vote':only&np.isin(layers['rate'],[1,2]),
        'turn_vote':only&(layers['rate']==3),
        'fallback_no_turn_path':(mask==3)&(layers['one_turn']==0),
        'fallback_both':(mask==3)&(layers['one_turn']==3),
        'no_physical':mask==0,
    }
    same(sum(s.astype(int) for s in strata.values()),np.ones_like(mask))
    prior_error=old[...,0]!=y
    for name,v in [*strata.items(),('total',np.ones_like(safe,bool))]:
        rescue=v&prior_error&~wrong
        damage=v&~prior_error&wrong
        assert int((prior_error&v).sum())-int((wrong&v).sum())==int(rescue.sum())-int(damage.sum())
        sequence.append([*heading,name,len(v),v.sum(),(v&wrong).sum(),(v&row['missed']).sum(),
                         (v&row['missed']&wrong).sum(),(v&prior_error).sum(),
                         rescue.sum(),damage.sum(),v.any(1).sum(),(v&wrong).any(1).sum(),
                         (v&(dp[...,1]!=y)).sum()])


def main():
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    doc=json.loads(get('results.json',{'results.json':SCORE}))
    bound=json.loads(get('bound.json',{'bound.json':doc['bound']}))
    checks=bound['sha256']
    with np.load(io.BytesIO(get('design.npz',checks))) as grid:
        release=grid['keep']
    assert len(release)==960 and release.sum()==864
    fixed=['split','optic','field','sensor','clock']
    variants=[[*fixed,'hypothetical_filter','groups','packets','angular_unavailable','singletons','ambiguous',
               'empty','wrong_singleton','excluded','groups_excluded','true_paths_removed',
               'packets_missing_true_path','groups_missing_true_path','groups_with_singleton',
               'groups_with_wrong_singleton']]
    sequence=[[*fixed,'source','groups','packets','wrong','uninformative','wrong_uninformative',
               'base_wrong','rescued','damaged','groups_present','groups_wrong','wrong_reversed']]
    for optic,laws in [('FD',['F','D']),('T',['FT','DT'])]:
        for f in 'GRT':
            for arm,policy in ARMS.items():
                units=[case(law+f+state+arm,doc,checks) for law in laws for state in 'CJ']
                for label,part in [('all',np.ones(960,bool)),('release',release)]:
                    row={k:np.concatenate([v[k][part] for v in units],axis=1) for k in units[0]}
                    tally(row,[label,optic,f,arm,policy],variants,sequence)
    file('exclusions',variants)
    file('decisions',sequence)


if __name__=='__main__':
    main()
