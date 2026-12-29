"""Independent arithmetic on published assignments. Tables never change the score."""
from pathlib import Path
from hashlib import sha256
from math import comb,exp,log,lgamma,fsum
import json,csv,io
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'duration'
BANK=ROOT/'trial'
LOCK='7797fcd3426b76685e14feba3bd6b9e6f18203bb90b822cae4b7ae57482b5694'
SCORE='a300fcac503ec60754eb896fbc09e2bf740019072aeadc23cf8812a32a25f600'
MOTION='JPSRYZ'
OPTICS=['normal','degraded']
SENSORS=['C','W']
PLAN=['even6','spread6','reserve6']
COST=['geometry_dp','median_dp','meter_dp','one_dp','outer_dp','majority',
      'clock_dp','naive_one','naive_interval']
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
    assert len(stats)==72
    flags=dict(risk=True,witnesses=True,unique=True,conservative=True)
    for k,a in stats.items():
        v=a['release']
        if k[0] in 'JPSR':
            flags['risk'] &= v['risk']
            if k.endswith('reserve6'):
                flags['unique'] &= v['coverage']['clock']['correct']==1728
        if a['all']['witness']:
            flags['witnesses'] &= a['all']['twins']==960
        flags['conservative'] &= v['coverage']['wide']['excluded']==0
    for row in order['tests']:
        name=row['family']
        flags[name]=flags.get(name,True) and row['decision']=='fewer'
    assert order['flags']==flags


def probability(k,n,x):
    if k==n:
        return x==1.
    if k==0:
        return abs((1-x)**n-.05/48)<1.e-10
    # Accumulate log probabilities in log form. The largest terms occur close to k.
    s=fsum(exp(lgamma(n+1)-lgamma(j+1)-lgamma(n-j+1)+j*log(x)+(n-j)*log(1-x))
           for j in range(k+1))
    return abs(s-.05/48)<1.e-9


def audit_masks(mask,dest,a):
    ok=mask==1+dest
    no=(mask==0)|((mask==1)&(dest==1))|((mask==2)&(dest==0))
    wrong=no&(mask!=0)
    k=int(np.any(no,axis=1).sum())
    expected=dict(correct=ok.sum(),both=(mask==3).sum(),empty=(mask==0).sum(),
                  wrong_single=wrong.sum(),excluded=no.sum(),groups=k)
    assert {**expected,'upper':a['upper']}==a
    assert probability(k,len(mask),a['upper'])
    assert a['correct']+a['both']+a['excluded']==mask.size
    return no


def matched(tag,p,y,sel,i,j,k,stats,loss):
    law,optic,plan,sensor=tag
    idx=sel,i,j,k
    truth=y['truth'][idx]
    pred=p['answer'][idx]
    valid=p['valid'][idx]
    count=valid.size
    sets=p['masks'][idx]
    mask=sets[...,1]
    outer=p['outer'][idx]
    for h,key in enumerate(('nominal','clock','wide','outer')):
        lost=audit_masks(outer if h==3 else sets[...,h],truth,stats['coverage'][key])
        if h==1:
            missing=lost
        if h<2:
            pre='naive_' if h==0 else ''
            assert loss[(*tag,pre+'set')][sel].sum()==count-stats['coverage'][key]['correct']
            assert loss[(*tag,pre+'missing')][sel].sum()==lost.sum()
    same_image=y['different_pixels'][idx]==0
    opposite=truth[:,0]!=truth[:,1]
    for attr in ['center','axis','rate','durations2','masks','valid','one','outer','query',
                 'price','nominal_price','answer']:
        q=p[attr][idx][same_image]
        same(q[:,0],q[:,1])
    # Compare clock offset, admissibility and shortest wrong-hypothesis duration.
    error=y['max_error'][idx]
    high=error>.1200000001
    late=y['offset'][sel,k]>8000
    assert not (missing&valid&~high&~late[:,None]).any()
    other=p['durations2'][idx][...,1,:]
    u=np.where(truth==0,other[...,1],other[...,0])[valid]
    dw=y['dwell'][sel,k]
    extreme=(law=='J' and k==1) or (law=='Y' and k==2)
    a=dict(groups=len(truth),n=count,invalid=count-int(valid.sum()),angle_bad=high.sum(),
           max_error=error.max(),beyond=late.sum(),same=same_image.sum(),
           twins=(same_image&opposite).sum(),two_touches=(y['fault'][sel,k].sum(-1)>=2).sum(),
           partial_touches=((dw>=1)&(dw<=21999)).sum(),
           more_unique=((outer==3)&((mask==1)|(mask==2))).sum(),
           other2_min=u.min() if u.size else None,other2_median=np.quantile(u,.5) if u.size else None,
           other2_le_100=(u<=200000).sum(),other2_le_120=(u<=240000).sum(),
           risk=not (missing.any() or late.any() or high.any() or (~valid).any())
                and stats['coverage']['clock']['upper']<.01,
           witness=extreme)
    assert set(a)==set(stats)-{'rules','coverage'}
    for key,v in a.items():
        assert stats[key]==v,(tag,key,v,stats[key])
    base=pred[:,:,3,0]==truth
    for l,policy in enumerate(COST):
        x=pred[:,:,l]
        good=x[:,:,0]==truth
        visible=(mask==3)|(mask==x[:,:,0]+1)
        data=dict(errors=(~good).sum(),reverse=(x[:,:,1]!=truth).sum(),
                  corrected=(~base&good).sum(),damaged=(base&~good).sum(),
                  outside_clock=(~visible).sum())
        assert stats['rules'][policy]==data,(tag,policy)
        assert data['errors']==loss[(*tag,policy)][sel].sum()
        assert data['corrected']-data['damaged']==int((~base).sum())-data['errors']
    if j==0:
        same(pred[:,:,0],pred[:,:,1])
        same(pred[:,:,0],pred[:,:,2])
    return stats


def comparisons():
    # Rebuild test order from the protocol, independently of b4516b_spec.
    for law in 'JPSR':
        for optic in OPTICS:
            for sensor in SENSORS:
                for base in PLAN[1::-1]:
                    for f in ('certified','combined','timing'):
                        ref='set' if f=='certified' else 'one_dp'
                        proposed='clock_dp' if f=='combined' else ref
                        yield f,[law]*2,optic,['reserve6',sensor,proposed],[base,sensor,ref]
                for ref in COST[:6]:
                    yield 'decoder',[law]*2,optic,['reserve6',sensor,'clock_dp'],['reserve6',sensor,ref]
                for base in PLAN:
                    for f,action in [('exclusion','missing'),('honesty','set')]:
                        yield f,[law]*2,optic,[base,sensor,action],[base,sensor,'naive_'+action]
            for base in PLAN:
                yield 'arrow',[law]*2,optic,[base,'W','one_dp'],[base,'C','one_dp']
                yield 'readout',[law]*2,optic,[base,'W','meter_dp'],[base,'W','median_dp']
    for a,b,k in [('P','J','spread6'),('Z','Y','reserve6')]:
        for optic in OPTICS:
            for sensor in SENSORS:
                for f,action in [('partial','clock_dp'),('retained','set')]:
                    yield f,[a,b],optic,[k,sensor,action],[k,sensor,action]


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
    rng=np.random.default_rng([4516214,idx])
    bootstrap=sum(v*s for v,s in zip(choices,rng.multinomial(len(h),chances,size=20000).T))
    bootstrap.sort()
    left=(bootstrap[499]*.025+bootstrap[500]*.975)*50/len(h)
    right=(bootstrap[19499]*.975+bootstrap[19500]*.025)*50/len(h)
    np.testing.assert_allclose([left,right,h.sum()*50/len(h)],[raw['lo'],raw['hi'],raw['gain_pp']],
                               atol=1.e-10,rtol=1.e-12)
    outcome='unresolved'
    if p*7040<2**n:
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
    assert (keep.reshape(48,-1).sum(1)==18).all()
    report=[[*heading,'groups','episodes','two_touches','partial_frames','max_angle','over_angle',
             'invalid','beyond_clock','same_pixels','identical_opposite','additional_vs_outer','min_other_ms',
             'median_other_ms','other_le_100','other_le_120','risk']]
    safety=[[*heading,'method','episodes','correct','both','empty','wrong_single','excluded',
             'groups_excluded','upper_pct']]
    rules=[[*heading,'policy','episodes','errors','error_pct','reverse_errors','expected_error_pct_5',
            'rescues_vs_one','damage_vs_one','outside']]
    pair=[['index','family','law','ref_law','optic','plan','exposure','method','ref_plan','ref_exposure',
           'ref_method','n','loss','ref_loss','gain_pp','low','high','wins','losses','ties','p','outcome']]
    groups=[['seed','release','law','optic','exposure','plan','different_pixels',
             'true_exit0','true_exit1','nominal0','nominal1','set0','set1','wide0','wide1','outer0','outer1',
             'required_keep0_ms','required_swap0_ms','required_keep1_ms','required_swap1_ms',
             'address0','address1','one0','one1','clock0','clock1','valid0','valid1','max_angle_rad',
             'offset_us','faults0','faults1',*['errors_'+name for name in COST]]]
    loss={}
    verified=0
    for law in MOTION:
        name=law+'_potential.npz'
        p=file(name,lock['sha256'][name])
        key=law+'_labels.npz'
        y=file(key,result['hashes'][key])
        assert y['truth'].shape==(960,2,2,3,2) and np.isin(y['truth'],[0,1]).all()
        assert p['answer'].shape==(960,2,2,3,2,9,2) and np.isin(p['answer'],[0,1]).all()
        assert np.isin(p['masks'],[0,1,2,3]).all()
        assert (p['outer']&p['pairwise']==p['outer']).all()
        assert (p['one']&p['outer']==p['one']).all()
        for x in [0,1]:
            left=p['masks'][...,x]
            right=p['masks'][...,x+1]
            same(left&right,left)
        same(p['masks'][...,1]&p['outer'],p['masks'][...,1])
        assert (np.diff(p['durations2'],axis=-2)<=0).all()
        durations=p['durations2']<=200000
        same(durations[...,0]+2*durations[...,1],p['masks'])
        actual=y['actual']
        assert np.diff(actual,axis=-1).min()>=25000
        same(abs(actual-np.array(list(lock['plans'].values()))*5000).max(-1),y['offset'])
        verified+=p['answer'].size
        for i,optic in enumerate(OPTICS):
            for j,sensor in enumerate(SENSORS):
                for k,plan in enumerate(PLAN):
                    tag=law,optic,plan,sensor
                    label='_'.join([law,optic,sensor,plan])
                    idx=slice(None),i,j,k
                    truth=y['truth'][idx]
                    changed=y['different_pixels'][idx]
                    valid=p['valid'][idx]
                    address=p['query'][idx]
                    masks=p['masks'][idx]
                    other=p['durations2'][idx][...,1,:]/2000
                    out=p['answer'][idx][...,0]
                    cases=(out!=truth[...,None]).sum(1)
                    for n,v in enumerate(COST):
                        loss[(*tag,v)]=cases[:,n]
                    for key,h in [('naive_',0),('',1)]:
                        w=masks[...,h]
                        loss[(*tag,key+'set')]=(w!=1+truth).sum(1)
                        loss[(*tag,key+'missing')]=((w!=3)&(w!=1+truth)).sum(1)
                    for split,sel in [('release',keep),('all',np.ones(960,bool))]:
                        st=matched(tag,p,y,sel,i,j,k,result['arms'][label][split],loss)
                        n=st['n']
                        title=[split,law,optic,sensor,plan]
                        cuts=[st[u]/2000 if st[u]!=None else '' for u in ('other2_min','other2_median')]
                        report.append([*title,st['groups'],n,st['two_touches'],st['partial_touches'],
                                       st['max_error'],st['angle_bad'],st['invalid'],st['beyond'],
                                       st['same'],st['twins'],st['more_unique'],*cuts,
                                       st['other2_le_100'],st['other2_le_120'],int(st['risk']) if law in 'JPSR' else ''])
                        for name,m in st['coverage'].items():
                            safety.append([*title,name,n,m['correct'],m['both'],m['empty'],m['wrong_single'],
                                           m['excluded'],m['groups'],100*m['upper']])
                        for key,a in st['rules'].items():
                            u,r=a['errors'],a['reverse']
                            rules.append([*title,key,n,u,100*u/n,r,(95*u+5*r)/n,
                                          a['corrected'],a['damaged'],a['outside_clock']])
                    counts=y['fault'][:,k].sum(-1)
                    ang=y['max_error'][idx].max(-1)
                    for f,seed in enumerate(g['seed']):
                        bound=[v if valid[f,w] else '' for w in (0,1) for v in other[f,w]]
                        groups.append([seed,int(keep[f]),law,optic,sensor,plan,changed[f],*truth[f],
                                       *masks[f].T.ravel(),*p['outer'][idx][f],*bound,*address[f],
                                       *out[f,:,3],*out[f,:,6],*valid[f].astype(int),ang[f],
                                       y['offset'][f,k],*counts[f],*cases[f]])
    assert verified==2488320 and len(result['tests'])==352
    for j,(row,test) in enumerate(zip(result['tests'],comparisons(),strict=True)):
        f,(a,b),optic,first,second=test
        assert test==tuple(row[q] for q in ('family','laws','optic','first','second'))
        statistic(loss[a,optic,*first][keep],loss[b,optic,*second][keep],j,row)
        pair.append([j+1,f,a,b,optic,*first,*second,row['n'],*row['errors'],row['gain_pp'],
                     row['lo'],row['hi'],row['wins'],row['losses'],row['ties'],row['p'],row['decision']])
    proof(result)
    print(verified,'conditional decisions independently counted')
    for name,rows in [('timing',report),('coverage',safety),('policy',rules),('contrasts',pair),('groups',groups)]:
        save(name,rows)


if __name__=='__main__':
    main()
