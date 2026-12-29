"""Post-score public tables. Keep scheduling mistakes separate from identity mistakes."""
import io
import csv
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import b4515j_calcheck as cal

ROOT=Path(__file__).resolve().parent/'b45'/'centering'
SCORE='35487c53df0c503b742c53dce45ae6cc8f52b8bafe9c163d7f8149c80cfb5a59'


def write(file,rows):
    buf=io.StringIO(newline='')
    assert all(len(row)==len(rows[0]) for row in rows)
    csv.writer(buf,lineterminator='\n').writerows(rows)
    path=ROOT/file
    data=buf.getvalue().encode('utf-8')
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print(file,len(rows)-1)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    content=(ROOT/'results.json').read_bytes()
    assert sha256(content).hexdigest()==SCORE
    r=json.loads(content)
    methods,clocks=r['methods'],r['controllers']
    table=[['cohort','population','clock','method','packets','accurate_errors','inverted_errors',
            'percent_accurate','percent_q5','min_accurate_per_group']]
    for label,pop in r['scores'].items():
        for k,record in pop.items():
            n=record['packets']
            for i,c in enumerate(clocks):
                for j,m in enumerate(methods):
                    if m not in ('pair','local','guard_dp','dp32','one_guard_dp','one_pair','one_blind'):
                        continue
                    u,v=record['errors'][i][j]
                    table.append([label,k,c,m,n,u,v,'%.9f'%(100*u/n),'%.9f'%((95*u+5*v)/n),
                                  record['min_per_group'][i][j][0]])
    with np.load(ROOT/'design.npz') as f:
        ids,keep=f['seed'],f['keep']
    tests=[['index','cohort','clock','method','reference_clock','reference_method','units',
            'candidate_errors','base_errors','gain_pp','lower_pp','upper_pp','wins','losses','ties','p','verdict']]
    for j,x in enumerate(r['tests']):
        outcome='lower' if x['passed'] else 'higher' if x['worse'] else 'unresolved'
        tests.append([j+1,x['cohort'],*x['candidate'],*x['base'],x['n'],*x['errors'],
                      x['gain_points'],*x['ci_points'],x['wins'],x['losses'],x['ties'],x['p'],outcome])
    fit=cal.model()
    prev=cal.old.model()
    stages={'all':np.ones(len(ids),bool),'release':keep}
    all_sets={'FD':['F','D'],'T':['FT','DT']}
    losses={}
    measured={}
    group=[['seed','condition','released','correct_clock','center16_clock','fisher16_clock',
            'paired16_clock','prev_aligned_clock','best_flat_clock','center16_score','fisher16_score',
            'paired16_score','prev_aligned_score','center16_dp_wrong','center16_learned_wrong',
            'fisher16_dp_wrong','prev_aligned_dp_wrong','correct_timed_dp_wrong']]
    def both(x):
        return {**cal.old.values(x[...,:13],prev),**cal.scores(x,fit)}
    key=['center16','fisher16','paired16','aligned_fit']
    ix=[clocks.index(k) for k in key]
    dp=methods.index('one_guard_dp')
    one=methods.index('one_pair')
    for k in ['F','D','FT','DT']:
        all_sets[k]=[k]
        arm=1 if k[0]=='F' else 2
        with np.load(ROOT/(k+'_potential.npz')) as d,np.load(ROOT/(k+'_labels.npz')) as y:
            scores=both(np.hstack([d['features'],d['extra']]))
            measured[k]=scores
            c=np.column_stack([d['choices'],np.full(len(ids),arm)])
            selected=d['uniform'][:,r['flat'].index(fit['flat_best'])]
            answers=d['policies'][:,:,:,[dp,one],0]
            errors=(answers!=y['truth'][...,None]).sum(2)
            current=errors[np.arange(len(ids))[:,None],c]
            assert (current[c!=arm]==1).all()
            losses[k]=(c!=arm,current)
            for i,seed in enumerate(ids):
                group.append([int(seed),k,int(keep[i]),'NAB'[arm],*['NAB'[c[i,j]] for j in ix],
                              'NAB'[selected[i]],*[float(scores[t][i]) for t in key],
                              *current[i,ix[0]].tolist(),int(current[i,ix[1],0]),
                              int(current[i,ix[3],0]),int(errors[i,arm,0])])
    timing=[['set','population','controller','groups','opportunities','missed','dp_errors',
             'dp_unresolved_wrong','dp_informative_wrong','one_pair_errors',
             'one_pair_unresolved_wrong','one_pair_informative_wrong']]
    for stage,take in stages.items():
        for pop,cohort in all_sets.items():
            missed=sum(losses[k][0][take].sum(0) for k in cohort)
            total=sum(losses[k][1][take].sum(0) for k in cohort)
            n=int(take.sum())
            for j,tag in enumerate(clocks):
                expected=r['scores'][stage][pop]['errors'][j]
                a,b=total[j]
                assert a==expected[dp][0] and b==expected[one][0]
                timing.append([stage,pop,tag,n,n*len(cohort),missed[j],a,missed[j],a-missed[j],
                               b,missed[j],b-missed[j]])
    ramp,_=cal.read()
    dev=both(ramp)
    cuts={**prev['thresholds'],**fit['thresholds']}
    mid=[['set','population','score','groups','strict_order','rank_ties','both_timed',
          'both_missed','missed_of_2n','mean_separation','midpoint_sd','sd_over_abs_separation',
          'mean_midpoint_minus_cut']]
    for stage in ('development','all','release'):
        for pop in (['ED'] if stage=='development' else ['FD','T']):
            for tag in list(cuts):
                if stage=='development':
                    e,d=dev[tag]
                else:
                    k1,k2=all_sets[pop]
                    e,d=[measured[k][tag][stages[stage]] for k in [k1,k2]]
                cut=cuts[tag]['cut']
                a,b=e<cut,d>=cut
                misses=int((~a).sum()+(~b).sum())
                if stage=='development':
                    assert misses==cuts[tag]['errors'],tag
                else:
                    assert misses==sum(int(losses[k][0][stages[stage],clocks.index(tag)].sum())
                                       for k in [k1,k2]),tag
                z=(e+d)/2
                separation=float((d-e).mean())
                sd=float(z.std())
                mid.append([stage,pop,tag,len(e),int((e<d).sum()),int((e==d).sum()),int((a&b).sum()),
                            int((~a&~b).sum()),misses,separation,sd,sd/abs(separation) if separation else '',
                            float(z.mean()-cut)])
    write('decoders.csv',table)
    write('timing.csv',timing)
    write('groups.csv',group)
    write('midpoints.csv',mid)
    write('contrasts.csv',tests)


if __name__=='__main__':
    main()
