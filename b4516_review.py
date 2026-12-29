"""Independent arithmetic on published assignments. Tables never change the score."""
from pathlib import Path
from hashlib import sha256
from math import comb,exp,log,lgamma,fsum
import json,csv,io
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'bursts'
BANK=ROOT/'trial'
LOCK='01221876fac4eaacf969add5c9f3892067c0b66fd76131e7c7aefc60910c8ebe'
SCORE='f843b4bb28bf428ef12dba2ed1f90796b648fe4287e6fddeec3f1ad7a3d86a4a'
MOTION='KESRL'
OPTICS=['normal','degraded']
SENSORS=['U','W']
PLAN=['center3','tight6','even6','spread6','spread7']
COST=['geometry_dp','median_dp','meter_dp','one_dp','interval_dp','majority']
same=np.testing.assert_array_equal


def file(name,h):
    data=(BANK/name).read_bytes()
    assert sha256(data).hexdigest()==h
    if name.endswith('.json'):
        return json.loads(data)
    with np.load(io.BytesIO(data)) as f:
        return dict(f)


def proof(order):
    stats=order['arms']
    assert len(stats)==100
    flags={'risk':True,'regime':True,'indistinguishable':True}
    for k,a in stats.items():
        v=a['release']
        if k[:1]!='L':
            flags['risk'] &= v['ok']
            if 'spread' in k:
                flags['regime'] &= v['correct']==1728
        if a['all']['witness']:
            flags['indistinguishable'] &= a['all']['twins']==960
    for row in order['tests']:
        name=row['family']
        flags[name]=flags.get(name,True) and row['decision']=='fewer'
    assert order['flags']==flags


def probability(k,n,x):
    if k==n:
        return x==1.
    if k==0:
        return abs((1-x)**n-.05/80)<1.e-10
    # Accumulate log probabilities in reverse order. The largest terms occur close to k.
    s=fsum(exp(lgamma(n+1)-lgamma(j+1)-lgamma(n-j+1)+j*log(x)+(n-j)*log(1-x))
           for j in range(k+1))
    return abs(s-.05/80)<1.e-9


def checks(stats,name,take,p,y,obs,violated,i,j,k,loss):
    raw=stats[name]
    pos=(take,i,j,k)
    answer=p['answer'][pos]
    dest=y['truth'][pos]
    mask=p['feasible'][pos]
    adj=p['pairwise'][pos]
    bad=violated[take]
    counts=y['fault'][take,k].sum(-1)
    lost=(mask==0)|((mask==1)&(dest==1))|((mask==2)&(dest==0))
    single=(mask==1)|(mask==2)
    right=single&~lost
    unique=int(right.sum())
    n=len(mask)
    tally=int(lost.any(axis=1).sum())
    assert probability(tally,n,raw['upper'])
    x=y['different_pixels'][pos]
    same_input=x==0
    opposite=dest[:,0]!=dest[:,1]
    conflicts=same_input&opposite
    assert not (lost&~bad).any()
    if same_input.any():
        for attr in ['axis','rate','center','query','feasible','scores','answer']:
            a=p[attr][pos][same_input]
            same(a[:,0],a[:,1])
    witness=(obs[0],PLAN[k]) in [('K','tight6'),('E','even6'),('L','tight6'),('L','spread6')]
    expected=dict(groups=n,packets=mask.size,fault_frames=counts.sum(),several_frames=(counts>=2).sum(),
                  violated=bad.sum(),peak_angle=y['max_angle_error'][pos].max(),
                  same=same_input.sum(),twins=conflicts.sum(),witness=witness,distinct_min=x.min(),
                  pair_single=((adj==1)|(adj==2)).sum(),new_single=(single&(adj==3)).sum(),
                  correct=unique,empty=(mask==0).sum(),both=(mask==3).sum(),
                  false_single=(lost&single).sum(),excluded=lost.sum(),affected=tally,
                  changed_by_guard=(answer[:,:,3,0]!=answer[:,:,4,0]).sum(),
                  ok=(not tally and raw['upper']<.01 and not bad.any()))
    assert not (answer[conflicts,0]!=answer[conflicts,1]).any()
    for key,v in expected.items():
        assert v==raw[key],(obs,key,v,raw[key])
    assert unique+raw['both']+raw['empty']+raw['false_single']==mask.size
    assert int(loss[(*obs,'set')][take].sum())==mask.size-unique
    if obs[0]=='L' and PLAN[k]=='spread6':
        a=y['extended'][take,i,j]
        lost2=(a==0)|((a==1)&(dest==1))|((a==2)&(dest==0))
        assert raw['wider']==dict(both=(a==3).sum(),excluded=lost2.sum())
    for index,key in enumerate(COST):
        row=raw['policies'][key]
        primary=answer[:,:,index,0]
        ok=primary==dest
        ok0=answer[:,:,3,0]==dest
        inside=((mask==3)|(mask==1+primary))
        check=dict(wrong=(~ok).sum(),wrong_report=(answer[:,:,index,1]!=dest).sum(),
                   rescued=(ok&~ok0).sum(),damaged=(ok0&~ok).sum(),
                   outside=(~inside).sum(),groups=(~ok).any(1).sum())
        assert check==row
        assert row['wrong']==loss[(*obs,key)][take].sum()
        assert row['wrong']+row['rescued']-row['damaged']==raw['policies']['one_dp']['wrong']
        if j==0 and index in (1,2):
            same(answer[:,:,0],answer[:,:,index])
    return raw


def comparisons():
    # Independent construction from the six pre-specified families.
    for law in 'KESR':
        for optic in OPTICS:
            for sensor in SENSORS:
                for family in ('coverage','total','same_dp','decoder'):
                    if family=='decoder':
                        pairs=[('spread6',k) for k in COST if k!='interval_dp']
                    elif family=='same_dp':
                        pairs=[(plan,'one_dp') for plan in ('tight6','even6')]
                    else:
                        pairs=[(k,'set' if family=='coverage' else 'one_dp') for k in PLAN if k!='spread6']
                    name={'coverage':'set','same_dp':'one_dp'}.get(family,'interval_dp')
                    for ref,method in pairs:
                        yield family,law,optic,['spread6',sensor,name],[ref,sensor,method]
            for plan in PLAN[:-1]:
                yield 'light',law,optic,[plan,'W','one_dp'],[plan,'U','one_dp']
                yield 'rate',law,optic,[plan,'W','meter_dp'],[plan,'W','median_dp']


def statistic(a,b,idx,raw):
    h=(np.asarray(b)-np.asarray(a)).astype(int)
    wins=len(h[h>0])
    losses=len(h[h<0])
    n=wins+losses
    small=min(wins,losses)
    u=1
    tail=1
    for j in range(1,small+1):
        u=u*(n-j+1)//j
        tail+=u
    p=min(2*tail,2**n)
    assert (wins,losses,len(h)-n)==(raw['wins'],raw['losses'],raw['ties'])
    assert str(p)==raw['p_num'] and n==raw['p_exp'] and raw['p']==p/(2**n)
    choices=list(sorted(set(h.tolist())))
    chances=[h.tolist().count(val)/len(h) for val in choices]
    rng=np.random.default_rng([4516114,idx])
    bootstrap=sum(v*s for v,s in zip(choices,rng.multinomial(len(h),chances,size=20000).T))
    bootstrap.sort()
    left=(bootstrap[499]*.025+bootstrap[500]*.975)*50/len(h)
    right=(bootstrap[19499]*.975+bootstrap[19500]*.025)*50/len(h)
    np.testing.assert_allclose([left,right,h.sum()*50/len(h)],[raw['lo'],raw['hi'],raw['gain_pp']],
                               atol=1.e-10,rtol=1.e-12)
    outcome='unresolved'
    if p*6080<2**n:
        if wins>losses and sum(b)>sum(a) and left>0:
            outcome='fewer'
        if losses>wins and sum(b)<sum(a) and right<0:
            outcome='more'
    assert raw['decision']==outcome
    assert raw['errors']==[sum(a),sum(b)] and raw['n']==len(h)*2


def save(name,rows):
    assert all(len(a)==len(rows[0]) for a in rows)
    out=io.StringIO(newline='')
    csv.writer(out,lineterminator='\n').writerows(rows)
    data=out.getvalue().encode()
    dest=ROOT/(name+'.csv')
    if dest.exists():
        assert dest.read_bytes()==data
    else:
        dest.write_bytes(data)
    print(name,len(rows)-1)


def main():
    if not __debug__:
        raise ValueError('Keep assertions')
    lock=file('bound.json',LOCK)
    result=file('results.json',SCORE)
    assert lock['policies']==COST and lock['laws']==list(MOTION)
    assert lock['conditions']==OPTICS and lock['exposure']==SENSORS
    assert result['lock']==LOCK and list(lock['plans'])==PLAN
    g=file('design.npz',lock['sha256']['design.npz'])
    keep=g['keep']
    assert len(keep)==960 and keep.sum()==864 and len(np.unique(g['seed']))==960
    heading=['split','law','optic','exposure','plan']
    report=[[*heading,'groups','episodes','faulted_frames','multi_frame_episodes','outside_bounds',
             'peak_angle_rad','identical_opposite_pairs','minimum_pixel_changes','pairwise_singletons',
             'new_singletons','correct_singletons','correct_pct','both','empty','wrong_singletons',
             'excluded','groups_excluded','upper_pct','conditional_pass','long_cap_both','long_cap_lost']]
    rules=[[*heading,'policy','episodes','errors','error_pct','reverse_errors','expected_error_pct_5',
            'rescues_vs_one','damage_vs_one','outside','groups_wrong']]
    pair=[['index','family','law','optic','plan','exposure','method','ref_plan','ref_exposure','ref_method',
           'n','loss','ref_loss','gain_pp','low','high','wins','losses','ties','p','outcome']]
    group=[['seed','release','law','optic','exposure','plan','different_pixels','true_exit0','true_exit1',
            'set0','set1','one0','one1','interval_prediction0','interval_prediction1','address0','address1',
            'max_angle_error','faults0','faults1',*['wrong_'+k for k in COST]]]
    loss={}
    verified=0
    for law in MOTION:
        name=law+'_potential.npz'
        p=file(name,lock['sha256'][name])
        key=law+'_labels.npz'
        y=file(key,result['hashes'][key])
        assert y['truth'].shape==(960,2,2,5,2) and np.isin(y['truth'],[0,1]).all()
        assert p['answer'].shape==(960,2,2,5,2,6,2) and np.isin(p['answer'],[0,1]).all()
        assert (p['feasible']&p['pairwise']==p['feasible']).all()
        assert (p['one']&p['feasible']==p['one']).all()
        verified+=p['answer'].size
        for i,optic in enumerate(OPTICS):
            for j,sensor in enumerate(SENSORS):
                for k,plan in enumerate(PLAN):
                    obs=law,optic,plan,sensor
                    tag='_'.join([law,optic,sensor,plan])
                    index=(slice(None),i,j,k)
                    truth=y['truth'][index]
                    changed=y['different_pixels'][index]
                    one=p['answer'][index][:,:,3,0]
                    got=p['answer'][index][:,:,4,0]
                    mask=p['feasible'][index]
                    actual=p['answer'][index][...,0]
                    cost=(actual!=truth[...,None]).sum(1)
                    assert np.isin(mask,[0,1,2,3]).all()
                    loss[(*obs,'set')]=(mask!=1+truth).sum(1)
                    for l,q in enumerate(COST):
                        loss[(*obs,q)]=cost[:,l]
                    angle=y['max_angle_error'][index]
                    flagged=(y['window_span'][:,k]>24)|(angle>.1200000001)
                    for split,selected in [('release',keep),('all',np.ones(960,bool))]:
                        s=checks(result['arms'][tag],split,selected,p,y,obs,flagged,i,j,k,loss)
                        n=s['packets']
                        title=[split,law,optic,sensor,plan]
                        wide=s.get('wider',{})
                        report.append([*title,s['groups'],n,s['fault_frames'],s['several_frames'],s['violated'],
                                       s['peak_angle'],s['twins'],s['distinct_min'],s['pair_single'],s['new_single'],
                                       s['correct'],100*s['correct']/n,s['both'],s['empty'],s['false_single'],
                                       s['excluded'],s['affected'],100*s['upper'],int(s['ok']) if law!='L' else '',
                                       wide.get('both',''),wide.get('excluded','')])
                        for q in COST:
                            a=s['policies'][q]
                            h,r=a['wrong'],a['wrong_report']
                            rules.append([*title,q,n,h,100*h/n,r,(95*h+5*r)/n,
                                          a['rescued'],a['damaged'],a['outside'],a['groups']])
                    address=p['query'][index]
                    count=y['fault'][:,k].sum(-1)
                    for f,seed in enumerate(g['seed']):
                        group.append([seed,int(keep[f]),law,optic,sensor,plan,changed[f],*truth[f],*mask[f],
                                      *one[f],*got[f],*address[f],max(angle[f]),*count[f],*cost[f]])
    assert verified==2304000
    assert len(result['tests'])==304
    for idx,(row,test) in enumerate(zip(result['tests'],comparisons(),strict=True)):
        family,law,optic,first,second=test
        assert test==tuple(row[q] for q in ('family','law','optic','first','second'))
        statistic(loss[law,optic,*first][keep],loss[law,optic,*second][keep],idx,row)
        pair.append([idx+1,family,law,optic,*first,*second,row['n'],*row['errors'],row['gain_pp'],
                     row['lo'],row['hi'],row['wins'],row['losses'],row['ties'],row['p'],row['decision']])
    proof(result)
    print(verified,'conditional decisions independently counted')
    for name,rows in [('coverage',report),('policy',rules),('contrasts',pair),('groups',group)]:
        save(name,rows)


if __name__=='__main__':
    main()
