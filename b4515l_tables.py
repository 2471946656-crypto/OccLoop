"""Export human-readable error decomposition, calibration, and paired evidence."""
from pathlib import Path
from hashlib import sha256
import io,csv,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'mosaic'
SCORE='35ed024e1153d338f2f015c4bc78181f0c4b25715e0d3cc66345e1454214a1c8'
ARMS={'FD':['F','D'],'T':['FT','DT']}
STATES='CSJR'
VIEWS={k:k for k in STATES}
VIEWS.update(stable='CS',changes='JR',all='CSJR')
METHODS=['one_guard_dp','one_pair','one_blind']
FOCUS={'W':['between16','fisher16','linear','mix','instant'],
       'M':['logit48','fisher48','fisher16','weighted','unprojected','view0','view1']}
MAIN='logit48'
RULES='mean median plane13 weighted fisher16 fisher48 logit48 unprojected view0 view1 between16'.split()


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


def export():
    if not __debug__ or sys.argv[1:]:
        raise RuntimeError('Run without arguments or -O')
    data=(ROOT/'results.json').read_bytes()
    assert sha256(data).hexdigest()==SCORE
    r=json.loads(data)
    names=r['controllers']
    methods=r['methods']
    with np.load(ROOT/'design.npz') as f:
        ids,beta,keep=f['seed'],f['beta'],f['keep']
    tests=[['index','optic','unit','state','exposure','clock','decoder','ref_exposure','ref_clock',
            'ref_decoder','trials','wrong','ref_wrong','gain_pp','ci_low_pp','ci_high_pp','wins',
            'losses','ties','p','decision']]
    for j,t in enumerate(r['tests'],1):
        outcome='lower' if t['passed'] else 'higher' if t['worse'] else 'unresolved'
        tests.append([j,t['cohort'],t['unit'],t['condition'],*t['candidate'],*t['base'],t['n'],
                      *t['errors'],t['gain_points'],*t['ci_points'],t['wins'],t['losses'],t['ties'],t['p'],outcome])
    retained=[['split','law','state','exposure','clock','groups','packets','correct_single','ambiguous',
               'excluded','lost_groups','missed_paths','outside','invalid','upper_percent','passed']]
    columns=[a+'_'+k for a,arm in FOCUS.items() for k in arm]
    groups=[['seed','released','law','state','beta_rad','target']+[k+'_clock' for k in columns]+
            [k+'_wrong_dp' for k in columns]+['W_oracle_dp','M_oracle_dp','M_main_pair','M_main_blind',
              'U_logit48_clock','W_between_margin','M_logit_margin','M_fisher48_margin']]
    timing=[['split','optic','state','exposure','clock','decoder','groups','opportunities','missed',
             'miss_pct','identities','wrong','missed_window_wrong','informative_window_wrong','error_pct',
             'inverted_wrong','q5_pct']]
    check=[['split','optic','state','exposure','clock','timings','missed','miss_pct','flipped_missed','flipped_pct']]
    corners=[['split','optic','state','identities','Wclock_Wdecoder','Mclock_Wdecoder','Wclock_Mdecoder',
              'Mclock_Mdecoder','saved_by_timing','saved_by_decoder_input','total_saved']]
    for optic,laws in ARMS.items():
        for law in laws:
            for state in STATES:
                target=1 if law[0]=='F' else 2
                take=[]
                wrong=[]
                perfect=[]
                for a,heads in FOCUS.items():
                    key=law+state+a
                    with np.load(ROOT/(key+'_potential.npz')) as p,np.load(ROOT/(key+'_labels.npz')) as y:
                        clocks=p['choices']
                        answer=p['policies'][:,:,:,[methods.index(m) for m in METHODS],0]
                        errors=(answer!=y['truth'][...,None]).sum(2)
                        selected=clocks[:,[names[a].index(t) for t in heads]]
                        picked=errors[np.arange(len(ids))[:,None],selected]
                        take.append(selected)
                        wrong.append(picked[:,:,0])
                        perfect.append(errors[:,target,0])
                        if a=='W':
                            between=p['local_margins'][:,RULES.index('between16')]
                        else:
                            extra=picked[:,0,1:]
                            uniform=p['uniform_choices'][:,RULES.index(MAIN)]
                            u=p['local_margins'][:,RULES.index(MAIN)]
                            v=p['local_margins'][:,RULES.index('fisher48')]
                for i,(choices,loss) in enumerate(zip(np.hstack(take),np.hstack(wrong),strict=True)):
                    groups.append([ids[i],int(keep[i]),law,state,beta[i],'NAB'[target],
                                   *['NAB'[k] for k in choices],*loss,perfect[0][i],perfect[1][i],
                                   *extra[i],'NAB'[uniform[i]],between[i],u[i],v[i]])
        for split,n in [('all',len(ids)),('release',int(keep.sum()))]:
            for law in laws:
                for state in STATES:
                    for a in FOCUS:
                        r0=r['conditions'][law+state+a][split]
                        for clock in 'NAB':
                            safe=r0['clocks'][clock]['safety']
                            retained.append([split,law,state,a,clock,n,safe['n'],safe['correct'],safe['ambiguous'],
                                             safe['excluded'],safe['lost_groups'],safe['removed'],safe['outside'],
                                             safe['invalid'],100*safe['upper'],int(safe['passed'])])
            for scope,sub in VIEWS.items():
                keys=[k+s for k in laws for s in sub]
                denom=len(keys)*n
                n_id=denom*2
                cross=np.sum([r['corners'][k][split] for k in keys],axis=0)
                ww,mw,wm,mm=cross.tolist()
                time=(ww-mw+wm-mm)/2
                downstream=(ww-wm+mw-mm)/2
                assert time+downstream==ww-mm
                corners.append([split,optic,scope,n_id,*cross,time,downstream,ww-mm])
                for a in FOCUS:
                    cells=[r['conditions'][k+a][split] for k in keys]
                    hits=np.sum([d['hits'] for d in cells],0)
                    total=np.sum([d['errors'] for d in cells],0)
                    miss=np.sum([d['timing']['local'] for d in cells],0)
                    flipped=np.sum([d['timing']['flipped'] for d in cells],0)
                    if a=='M':
                        uniform=np.sum([d['timing']['uniform'] for d in cells],0)
                    for j,head in enumerate(RULES):
                        check.append([split,optic,scope,a,head,denom,miss[j],100*miss[j]/denom,
                                      flipped[j],100*flipped[j]/denom])
                        if a=='M':
                            check.append([split,optic,scope,'U',head,denom,uniform[j],100*uniform[j]/denom,'',''])
                    for j,head in enumerate(names[a]):
                        count=denom-int(hits[j])
                        for m in METHODS:
                            cost,other=total[j,methods.index(m)].tolist()
                            assert cost>=count
                            if head==FOCUS[a][0] and m==METHODS[0]:
                                assert cost==(ww if a=='W' else mm)
                            timing.append([split,optic,scope,a,head,m,n,denom,count,100*count/denom,n_id,cost,
                                           count,cost-count,100*cost/n_id,other,(95*cost+5*other)/n_id])
    for name,rows in [('contrasts',tests),('retention',retained),('groups',groups),('timing',timing),
                      ('direction',check),('corners',corners)]:
        write(name,rows)


if __name__=='__main__':
    export()
