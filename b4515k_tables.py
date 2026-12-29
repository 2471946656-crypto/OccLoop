"""Export human-readable error decomposition, calibration, and paired evidence."""
from pathlib import Path
from hashlib import sha256
import io,csv,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'registration'
SCORE='5e6b6828c8b50363292a2f268fee71a247f55ee1305e0daf7318fde0d845a88c'
ARMS={'FD':['F','D'],'T':['FT','DT']}
STATES='CSJR'
VIEWS={k:k for k in STATES}
VIEWS.update(stable='CS',changes='JR',all='CSJR')
METHODS=['one_guard_dp','one_pair','one_blind']
FOCUS=['fisher16','fitted','mix','linear','instant','persistent']
LATENT=['mix','linear','instant','persistent']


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
    focus=[names.index(k) for k in FOCUS]
    tests=[['index','optic','state','clock','decoder','reference_state','ref_clock','ref_decoder',
            'identities','wrong','ref_wrong','gain_pp','ci_low_pp','ci_high_pp','wins','losses',
            'ties','p','decision']]
    for j,t in enumerate(r['tests'],1):
        outcome='lower' if t['passed'] else 'higher' if t['worse'] else 'unresolved'
        tests.append([j,t['cohort'],*t['candidate'],*t['base'],t['n'],*t['errors'],t['gain_points'],
                      *t['ci_points'],t['wins'],t['losses'],t['ties'],t['p'],outcome])
    retained=[['split','law','state','clock','groups','packets','correct_single','ambiguous',
               'excluded','lost_groups','missed_paths','outside','invalid','upper_percent','passed']]
    groups=[['seed','released','law','state','beta_rad','estimated_rad','p_C','p_S','p_J','p_R',
             'p_late','target']+[k+'_clock' for k in FOCUS]+[k+'_wrong_dp' for k in FOCUS]+
            ['mix_wrong_pair','mix_wrong_blind','informed_clock_wrong_dp']]
    timing=[['split','optic','state','clock','decoder','groups','opportunities','missed','miss_pct',
             'identities','wrong','missed_window_wrong','informative_window_wrong','error_pct',
             'inverted_wrong','q5_pct']]
    scores=[['split','optic','state','clock','nll','brier','mean_late_probability','mix_mean_C','mix_mean_S',
             'mix_mean_J','mix_mean_R','mix_mean_switch','estimate_history_mae_rad','estimate_current_mae_rad']]
    auc=[['split','optic','change_auroc','mean_p_change_when_stable','mean_p_change_when_changed']]
    for optic,laws in ARMS.items():
        for law in laws:
            for state in STATES:
                key=law+state
                with np.load(ROOT/(key+'_potential.npz')) as p,np.load(ROOT/(key+'_labels.npz')) as y:
                    c=np.column_stack([p['choices'],y['diagnostic']])
                    selected=c[:,focus]
                    off=p['offset'][:,-1]
                    prob=p['state_prob']
                    late=np.exp(-np.logaddexp(0.,-p['margins'][:,-4]))
                    answer=p['policies'][:,:,:,[methods.index(m) for m in METHODS],0]
                    errors=(answer!=y['truth'][...,None]).sum(2)
                    pick=errors[np.arange(len(ids))[:,None],c]
                    arm=1 if law[0]=='F' else 2
                    assert (pick[c!=arm]==1).all()
                    for split,take in [('all',np.ones(len(ids),bool)),('release',keep)]:
                        rec=r['conditions'][key][split]
                        np.testing.assert_array_equal(pick[take].sum(0),
                            np.array(rec['errors'])[:,[methods.index(m) for m in METHODS],0])
                        np.testing.assert_array_equal((c[take]==arm).sum(0),rec['hits'])
                    for i,seed in enumerate(ids):
                        f=lambda x:format(float(x),'.12g')
                        groups.append([int(seed),int(keep[i]),law,state,f(beta[i]),f(off[i]),
                                       *[f(x) for x in prob[i]],f(late[i]),'NAB'[arm],
                                       *['NAB'[j] for j in selected[i]],*pick[i,focus,0].tolist(),
                                       *pick[i,focus[2],1:].tolist(),int(pick[i,-1,0])])
        for split,n in [('all',len(ids)),('release',int(keep.sum()))]:
            for law in laws:
                for state in STATES:
                    r0=r['conditions'][law+state][split]
                    for clock in 'NAB':
                        safe=r0['clocks'][clock]['safety']
                        retained.append([split,law,state,clock,n,safe['n'],safe['correct'],safe['ambiguous'],
                                         safe['excluded'],safe['lost_groups'],safe['removed'],safe['outside'],
                                         safe['invalid'],100*safe['upper'],int(safe['passed'])])
            q=r['metrics'][split][optic]
            auc.append([split,optic,q['change_auc'],q['mean_static'],q['mean_change']])
            for scope,sub in VIEWS.items():
                keys=[k+s for k in laws for s in sub]
                cells=[r['conditions'][k][split] for k in keys]
                denom=len(cells)*n
                n_id=denom*2
                hits=np.sum([d['hits'] for d in cells],0)
                total=np.sum([d['errors'] for d in cells],0)
                for j,head in enumerate(names):
                    miss=denom-int(hits[j])
                    for m in METHODS:
                        a,b=total[j,methods.index(m)].tolist()
                        assert a>=miss
                        timing.append([split,optic,scope,head,m,n,denom,miss,100*miss/denom,n_id,a,
                                       miss,a-miss,100*a/n_id,b,(95*a+5*b)/n_id])
                def mean(name):
                    return np.mean([q['conditions'][k][name] for k in keys],axis=0)
                state=mean('mean_state')
                for j,head in enumerate(LATENT):
                    scores.append([split,optic,scope,head,mean('nll')[j],mean('brier')[j],mean('mean_late')[j],
                                   *state.tolist(),state[2:].sum(),mean('history_mae')[-1],mean('current_mae')[-1]])
    for k,table in [('contrasts',tests),('retention',retained),('groups',groups),('timing',timing),
                    ('confidence',scores),('change',auc)]:
        write(k,table)


if __name__=='__main__':
    export()
