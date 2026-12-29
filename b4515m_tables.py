"""Export human-readable error decomposition, calibration, and paired evidence."""
from pathlib import Path
from hashlib import sha256
import io,csv,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'spectrum'
SCORE='2bd953743539cf64cdb69cc53b53738f37b4e9e91fad9b6077f97ded507b5c5c'
ARMS={'FD':['F','D'],'T':['FT','DT']}
STATES='CJ'
FIELDS='GRT'
METHODS=['one_guard_dp','one_pair','one_blind']
FOCUS={'W':['balance_between16','raw_between16','fisher16','linear','mix','instant'],
       'L':['shared_logit48','raw_logit48','balance_logit48','shared_fisher16','shared_fisher48',
            'shared_weighted','shared_plane13','shared_view0','shared_view1']}
MAIN='shared_logit48'


def write(name,rows):
    assert all(len(x)==len(rows[0]) for x in rows)
    buf=io.StringIO(newline='')
    csv.writer(buf,lineterminator='\n').writerows(rows)
    new=buf.getvalue().encode()
    p=ROOT/(name+'.csv')
    if p.exists():
        assert new==p.read_bytes()
    else:
        p.write_bytes(new)
    print(name,len(rows)-1)


def directions(law,grid):
    # Simulation-only post-score diagnostic, kept separate from prediction.
    result=[]
    for j in range(24):
        with np.load(ROOT/'bank'/f'{law}_{j:02d}.npz') as f:
            h=f['hom']
            shift=grid['slope'][40*j:40*j+40]
            direction=np.sign(np.linalg.det(h)*h[:,:,2,2])
            pts=f['actual'][:,0,4]
            z=h[:,:,None,2,2]+np.einsum('nvi,ndi->nvd',h[:,:,2,:2],pts)
            assert (z*h[:,:,None,2,2]>0).all()
            motion=f['parameters'][:,2]*f['polarity'][:,4]
            orientation=direction*motion[:,None]
            aligned=shift*orientation>0
            result.append((aligned if law[0]=='F' else ~aligned).sum(1))
    return np.concatenate(result)


def export():
    assert __debug__
    data=(ROOT/'results.json').read_bytes()
    assert sha256(data).hexdigest()==SCORE
    r=json.loads(data)
    names=r['controllers']
    methods=r['methods']
    dp=methods.index(METHODS[0])
    with np.load(ROOT/'design.npz') as f:
        grid=dict(f)
    seed,keep=grid['seed'],grid['keep']
    indices=np.arange(len(seed))
    tests=[['index','family','optic','unit','field','sensor','clock','decoder','ref_field','ref_sensor',
            'ref_clock','ref_decoder','trials','wrong','ref_wrong','gain_pp','ci_low_pp','ci_high_pp',
            'wins','losses','ties','p','decision']]
    for j,t in enumerate(r['tests'],1):
        outcome='lower' if t['passed'] else 'higher' if t['worse'] else 'unresolved'
        tests.append([j,t['family'],t['cohort'],t['unit'],*t['candidate'],*t['base'],t['n'],
                      *t['errors'],t['gain_points'],*t['ci_points'],t['wins'],t['losses'],t['ties'],t['p'],outcome])
    retained=[['split','law','field','state','sensor','clock','groups','packets','correct_singleton',
               'ambiguous','empty','lost','affected_groups','removed_paths','answers_outside','invalid',
               'simultaneous_upper_pct','passed']]
    rows=[['split','optic','field','state','sensor','clock','decoder','groups','timing_trials','missed',
           'missed_pct','identities','wrong','wrong_pct','informative_window_wrong','wrong_if_reversed',
           'expected_pct_at_5']]
    angles=[['split','optic','field','law','adverse_views','timing_trials','missed','missed_pct',
             'identities','wrong','wrong_pct','selected_singletons','lost']]
    corner_table=[['split','optic','field','identities','Wclock_Wimage','Lclock_Wimage','Wclock_Limage',
                   'Lclock_Limage','timing_gain','image_gain','gain','changed_time','rescued','damaged',
                   'changed_Wclock_answer','changed_Lclock_answer','both_wrong','both_right']]
    coverage=[['split','optic','field','sensor','clock','groups','identities','singleton','two','empty',
               'excluded','groups_with_singleton','groups_with_exclusion','wrong_singleton','wrong_DP']]
    labels=[a+'_'+rule for a,lst in FOCUS.items() for rule in lst]
    units=[['seed','release','optic','field','law','state','camera_radians','lambda0','lambda1','adverse',
            'target','U_shared_logit48',*labels,*['errors_'+k for k in labels],
            'Wclock_Wimage','Lclock_Wimage','Wclock_Limage','Lclock_Limage','rescued','damaged',
            'W_singletons','L_singletons','W_margin','L_margin','U_margin']]
    for optic,laws in ARMS.items():
        adverse={law:directions(law,grid) for law in laws}
        for field in FIELDS:
            ledger=[]
            bins=[]
            chosen={a:[] for a in FOCUS}
            for law in laws:
                needed=1 if law[0]=='F' else 2
                for state in STATES:
                    head=law+field+state
                    result,clocks,losses,counts,margin=[],[],[],[],[]
                    for a,rules in FOCUS.items():
                        key=head+a
                        with np.load(ROOT/(key+'_potential.npz')) as p,np.load(ROOT/(key+'_labels.npz')) as f:
                            slots=p['choices'][:,[names[a].index(k) for k in rules]]
                            clock=slots[:,0]
                            truth=f['truth'][:,0]
                            answer=p['policies'][:,:,:,dp,0]
                            mask=p['mask'][indices,clock]
                            wrong=answer!=truth[:,None]
                            if a=='W':
                                prior=truth
                            else:
                                np.testing.assert_array_equal(prior,truth)
                            result.append(wrong)
                            clocks.append(slots)
                            losses.append(wrong.sum(2)[indices[:,None],slots])
                            single=(mask==1)|(mask==2)
                            lost=(mask&(1<<truth))==0
                            err=wrong[indices,clock]
                            np.testing.assert_array_equal(err[single],lost[single])
                            chosen[a].append((mask,lost,err))
                            counts.append(single.sum(1))
                            margin.append(p['margins'][:,names[a].index(rules[0])-3])
                            if a=='L':
                                uniform=p['flat_margin']
                                bins.append((law,adverse[law],clock!=needed,err.sum(1),single.sum(1),lost.sum(1)))
                    ww,lw,wl,ll=corner=[x[indices,z[:,0]] for x in result for z in clocks]
                    rescued=(ww&~ll).sum(1)
                    damaged=(~ww&ll).sum(1)
                    change=2*(clocks[0][:,0]!=clocks[1][:,0])
                    tally=np.column_stack([*(x.sum(1) for x in corner),change,rescued,damaged,
                                           (ww!=wl).sum(1),(lw!=ll).sum(1),(ww&ll).sum(1),(~(ww|ll)).sum(1)])
                    ledger.append(tally)
                    picked,errors=np.hstack(clocks),np.hstack(losses)
                    for i,g in enumerate(seed):
                        units.append([g,int(keep[i]),optic,field,law,state,grid['beta'][i],*grid['slope'][i],
                                      adverse[law][i],'NAB'[needed],'AB'[int(uniform[i]>=0)],
                                      *['NAB'[k] for k in picked[i]],*errors[i],*tally[i,:4],rescued[i],damaged[i],
                                      counts[0][i],counts[1][i],margin[0][i],margin[1][i],uniform[i]])
            for split,take in [('release',keep),('all',np.ones_like(keep))]:
                n=int(take.sum())
                keys=[k+field+s for k in laws for s in STATES]
                totals=sum(x[take].sum(0) for x in ledger)
                ww,lw,wl,ll=totals[:4].tolist()
                np.testing.assert_array_equal(totals[:4],np.sum([r['corners'][k][split] for k in keys],0))
                assert ww-ll==totals[5]-totals[6]
                assert totals[5]+totals[6]+totals[-2]+totals[-1]==8*n
                delta=(ww-lw+wl-ll)/2
                corner_table.append([split,optic,field,n*8,ww,lw,wl,ll,delta,ww-ll-delta,ww-ll,*totals[4:]])
                for v in [*laws,'all']:
                    data=[np.column_stack(row[1:])[take] for row in bins if v in (row[0],'all')]
                    combined=np.vstack(data)
                    for j in [0,1,2,'all']:
                        img=combined[combined[:,0]==j] if isinstance(j,int) else combined
                        m=len(img)
                        misses,err,single,lost=img[:,1:].sum(0)
                        angles.append([split,optic,field,v,j,m,misses,100*misses/m if m else '',2*m,
                                       err,50*err/m if m else '',single,lost])
                        if v=='all' and j=='all':
                            assert err==ll
                for a,cl in FOCUS.items():
                    mask,lost,err=(np.hstack([x[j][take] for x in chosen[a]]) for j in range(3))
                    single=(mask==1)|(mask==2)
                    coverage.append([split,optic,field,a,cl[0],n,mask.size,single.sum(),(mask==3).sum(),
                                     (mask==0).sum(),lost.sum(),single.any(1).sum(),lost.any(1).sum(),
                                     (single&lost).sum(),err.sum()])
                    assert err.sum()==(ww if a=='W' else ll)
                    for state,selection in [('all',STATES),('C','C'),('J','J')]:
                        selected=[]
                        for law in laws:
                            for s in selection:
                                stat=r['conditions'][law+field+s+a][split]
                                selected.append(stat)
                                if state=='all':
                                    for slot in 'NAB':
                                        safe=stat['clocks'][slot]['safety']
                                        retained.append([split,law,field,s,a,slot,n,safe['n'],safe['correct'],
                                                         safe['ambiguous'],safe['empty'],safe['excluded'],
                                                         safe['lost_groups'],safe['removed'],safe['outside'],
                                                         safe['invalid'],100*safe['upper'],int(safe['passed'])])
                        trials=n*len(selected)
                        hits=np.sum([v['hits'] for v in selected],0)
                        costs=np.sum([v['errors'] for v in selected],0)
                        if a=='L':
                            main,flat=np.sum([v['timing'] for v in selected],0)
                            assert hits[names['L'].index(MAIN)]+main==trials
                            rows.append([split,optic,field,state,'U',MAIN,'',n,trials,flat,100*flat/trials,
                                         '','','','','',''])
                        for j,head in enumerate(names[a]):
                            misses=trials-int(hits[j])
                            for method in METHODS:
                                z,q=costs[j,methods.index(method)].tolist()
                                assert z>=misses
                                if state=='all' and method==METHODS[0] and head==cl[0]:
                                    assert z==(ww if a=='W' else ll)
                                rows.append([split,optic,field,state,a,head,method,n,trials,misses,
                                             100*misses/trials,2*trials,z,50*z/trials,z-misses,q,
                                             (95*z+5*q)/(2*trials)])
    for label,items in [('contrasts',tests),('retention',retained),('timing',rows),('orientation',angles),
                        ('changes',corner_table),('coverage',coverage),('groups',units)]:
        write(label,items)


if __name__=='__main__':
    export()
